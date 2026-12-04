"""Shared assertions for two separate <=7-update CPU integration invocations."""
from __future__ import annotations

import contextlib
import io
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from diverge_v2_helpers import ROOT
from diverge_v2_fixtures import fixture,Tokenizer,Processor,isolated_directory
from diverge_v2.data import official_dataset,build_roles,role_loader,PairedViews
from diverge_v2.training import train_run,UpdateBudget
from diverge_v2.evaluation import evaluate_run
from diverge_v2.reporting import report,recompute
from diverge_v2.retention import retire
from diverge_v2.provenance import root_of,read_sealed,read_csv
from diverge_v2 import training


class InterruptedAfterEpoch(RuntimeError):pass


def pipeline(case,dataset):
    logging.shutdown()
    with isolated_directory(dataset) as directory:
        path=Path(directory);cfg,base,manifests,plan,item,model,total=fixture(path,dataset)
        case.assertLessEqual(total,int(os.environ.get('DIVERGE_V2_SMOKE_MAX_SAMPLES','32')))
        ds=official_dataset(base,'train',Tokenizer(),Processor())
        roles,record=build_roles(ds,cfg,base,root_of(cfg)/'data_roles.json')
        case.assertEqual({k:len(v) for k,v in roles.items()},dict(fit=2,reliability_fit=2,development=2,calibration_A=2,calibration_B=2))
        batch=next(iter(role_loader(roles['fit'],cfg,base,42,1,teacher=True,training=True)))
        case.assertEqual(tuple(batch['pixel_values'].shape),(2,3,8,8));case.assertEqual(tuple(batch['input_ids'].shape),(2,4))
        case.assertEqual(set(batch['id']),{r['id'] for r in roles['fit'].rows})
        a=PairedViews(roles['fit'],cfg,42,1,['student'],teacher=True)[0]
        b=PairedViews(roles['fit'],cfg,42,1,['student'],teacher=True)[0]
        import torch
        torch.testing.assert_close(a['pixel_values'],b['pixel_values'],atol=0,rtol=0)
        case.assertEqual(a['labels'].item(),b['labels'].item());case.assertEqual(a['group_id'],b['group_id'])
        torch.testing.assert_close(a['clean_pixel_values'],roles['fit'].get_item(0)['pixel_values'],atol=0,rtol=0)
        root=root_of(cfg)/'core'/item['run_id'];budget=UpdateBudget(int(os.environ.get('DIVERGE_V2_SMOKE_MAX_STEPS','10')))
        original=training.write_json
        def interrupt(marker,value):
            if Path(marker)==root/'stage_completion.json':raise InterruptedAfterEpoch('Deliberate interruption after epoch-boundary state')
            return original(marker,value)
        output=io.StringIO()
        try:
            with contextlib.redirect_stdout(output):
                with patch.object(training,'write_json',side_effect=interrupt):
                    with case.assertRaises(InterruptedAfterEpoch):train_run(cfg,base,item,plan,roles,record,root,model=model,smoke=True,budget=budget)
                case.assertEqual(budget.total,7)
                complete=train_run(cfg,base,item,plan,roles,record,root,model=model,resume=True,smoke=True,budget=budget)
                case.assertEqual(complete['optimizer_updates']['total'],7)
                auxiliary=json.loads((root/'auxiliary.json').read_text(encoding='utf8'))
                case.assertEqual(auxiliary['sequence'],['CAR_fit','calibration_A','utility_fit','calibration_B'])
                case.assertEqual(set(auxiliary['role_ids']['reliability_fit']),{r['id'] for r in roles['reliability_fit'].rows})
                case.assertFalse(set(auxiliary['role_ids']['calibration_A'])&set(auxiliary['role_ids']['calibration_B']))
                from diverge_v2 import evaluation as evaluation_module
                writer=evaluation_module.write_csv
                def report_before_summary(marker,rows):
                    if Path(marker).name=='summary.csv':case.assertEqual(output.getvalue().count('=== V2 TEST '),len(base['data']['test_splits']))
                    return writer(marker,rows)
                with patch.object(evaluation_module,'write_csv',side_effect=report_before_summary):
                    evaluation=evaluate_run(cfg,base,item,plan,root,Tokenizer(),Processor(),model=model,smoke=True)
                case.assertEqual(evaluation['threshold'],complete['threshold'])
                recomputed,raw=recompute(root,base,complete,evaluation)
                case.assertEqual(len(recomputed),len(base['data']['test_splits']))
                case.assertEqual(len(raw),2*len(base['data']['test_splits']))
                result=report(cfg,base,'core',fixture_plan=plan)
                case.assertEqual(result['consistency']['measured_test_runs'],0)
                case.assertEqual(result['consistency']['smoke_excluded'],1)
                case.assertEqual(len(list(Path(result['directory']).glob('Table_*.csv'))),12)
                case.assertTrue((Path(result['directory'])/'tables.docx').is_file())
                for name in ('T2','T3'):
                    case.assertEqual(read_csv(Path(result['directory'])/('Table_'+name+'.csv'))[0]['status'],'pending')
                retired=retire(root,item,cfg,require_test=True)
                case.assertTrue((root/'best.pt').exists());case.assertFalse((root/'last.pt').exists())
                case.assertTrue(retired['retired'])
                again=train_run(cfg,base,item,plan,roles,record,root,model=model,resume=True,smoke=True,budget=budget)
                case.assertEqual(again['sha256'],complete['sha256']);case.assertEqual(budget.total,7)
                damaged=root/'evaluation'/('predictions_'+base['data']['test_splits'][0]+'.csv')
                original_bytes=damaged.read_bytes();damaged.write_bytes(original_bytes+b'changed\n')
                with case.assertRaises(ValueError):recompute(root,base,complete,evaluation)
                damaged.write_bytes(original_bytes)
            text=output.getvalue()
            case.assertIn('V2 VALIDATION base epoch 1 clean classification_report',text)
            case.assertIn('V2 VALIDATION evidence epoch 1 stress classification_report',text)
            case.assertIn('V2 VALIDATION joint epoch 1 stress classification_report',text)
            case.assertIn('V2 TEST '+base['data']['test_splits'][0]+' classification_report',text)
            print(json.dumps({'dataset':dataset,'fixture_total_items':total,'fit_samples':2,'evaluation_per_split':2,
                'epochs_per_stage':1,'main_updates':3,'auxiliary_updates':4,'total_updates':budget.total,
                'interrupted_epoch_resume':True,'finite_checkpoint':True,'classification_report':True,
                'scientific_smoke_exclusion':True,'checkpoint_retirement':True,'pretrained_validation':False,
                'evidence_status':'smoke','temporary_files_removed_on_context_exit':True}),flush=True)
        finally:
            for handler in logging.getLogger().handlers[:]:
                handler.close();logging.getLogger().removeHandler(handler)


BaseCase=unittest.TestCase
