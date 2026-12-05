"""JSON role-lock regression and narrowly scoped pre-training metadata recovery.

Ten synthetic image/text records, no encoders/optimizer updates or real data.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from diverge_v2_helpers import ROOT,configuration
from diverge_v2_fixtures import Tokenizer,Processor
from diverge_v2.data import official_dataset,build_roles
from diverge_v2 import registry
from diverge_v2.provenance import (source_manifest,sealed,write_json,read_sealed,
    file_hash,root_of,digest)
from diverge_v2.controller import _authorized


class RoleLockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parent=ROOT/'data/mirage_news';cls.created_parent=not parent.exists()
        parent.mkdir(parents=True,exist_ok=True)
        cls.storage=TemporaryDirectory(prefix='.v2-role-lock-',dir=parent)
        cls.root=Path(cls.storage.name);assert cls.root.resolve().is_relative_to(ROOT.resolve())
        (cls.root/'prepared/images').mkdir(parents=True);(cls.root/'raw').mkdir()
        rng=np.random.default_rng(772)
        rows=[]
        for index in range(10):
            path=cls.root/'prepared/images'/f'{index}.png'
            Image.fromarray(rng.integers(0,256,(8,8,3),dtype=np.uint8)).save(path)
            rows.append({'id':f'train-{index}','split':'train','label':index%2,
                'text':f'Synthetic role-lock fixture article {index}', 'image_path':str(path)})
        (cls.root/'prepared/train.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
        cls.old_source=json.loads((ROOT/'docs/verification/diverge_v2_release_c84acc6_tests.json').read_text(encoding='utf8'))['source']
        if cls.old_source['numerical_sha256']!=registry._ROLE_JSON_SOURCE:
            raise AssertionError('Recovery tests require the preserved authentic pre-patch source inventory')

    @classmethod
    def tearDownClass(cls):
        cls.storage.cleanup()
        parent=ROOT/'data/mirage_news'
        if cls.created_parent and not any(parent.iterdir()):parent.rmdir()

    def setUp(self):
        # Exercise the historical metadata transition against its exact release
        # target, independent of later separately verified diagnostic patches.
        target=json.loads((ROOT/'docs/verification/diverge_v2_role_lock_fix.json').read_text(encoding='utf8'))['source']
        target_patch=patch.object(registry,'source_manifest',return_value=target)
        target_patch.start();self.addCleanup(target_patch.stop)
        self.cfg,self.base=configuration()
        self.cfg.update(output_root=str(self.root/'o'/digest(self._testMethodName)[:8]),protocol_id='role_lock_fixture')
        self.cfg['roles']['fractions']={'fit':.2,'reliability_fit':.2,'calibration':.4,'development':.2}
        self.base['data'].update(root=str(self.root),raw_dir=str(self.root/'raw'),
            parquet_dir=str(self.root/'raw'),
            prepared_dir=str(self.root/'prepared'),image_dir=str(self.root/'prepared/images'),
            prepare_log=str(self.root/'prepared/preparation.log'))
        self.dataset=official_dataset(self.base,'train',None,None)
        self.protocol=root_of(self.cfg)
        self.roles,self.role_record=build_roles(self.dataset,self.cfg,self.base,self.protocol/'data_roles.json')

    def old_preflight(self):
        new=registry.register(self.cfg,self.base,'development',persist=False)
        old=sealed({**{k:v for k,v in new.items() if k!='sha256'},'numerical_sha256':registry._ROLE_JSON_SOURCE})
        write_json(self.protocol/'development/plan.json',old)
        # A fixture receipt only: no hardware pass or empirical run is asserted.
        preflight=sealed({'status':'production_preflight_passed','evidence_status':'smoke_metadata_fixture',
            'numerical_sha256':registry._ROLE_JSON_SOURCE,'plan_sha256':old['sha256'],
            'config_sha256':old['config_sha256'],'roles_sha256':self.role_record['sha256']})
        write_json(self.protocol/'development/preflight.json',preflight)
        write_json(self.protocol/'source_manifests'/(registry._ROLE_JSON_SOURCE+'.json'),
            {k:self.old_source[k] for k in ('mechanism','numerical_sha256','files','legacy_inventory_sha256')})
        return old,new,preflight

    def test_preflight_then_processor_loaded_build_preserves_exact_role_lock(self):
        path=self.protocol/'data_roles.json';original=path.read_bytes()
        loaded=official_dataset(self.base,'train',Tokenizer(),Processor())
        roles,record=build_roles(loaded,self.cfg,self.base,path)
        self.assertEqual(path.read_bytes(),original)
        self.assertEqual(record,self.role_record)
        self.assertEqual(record,read_sealed(path))
        self.assertEqual({k:[r['id'] for r in v.rows] for k,v in roles.items()},record['roles'])
        for value in record['counts'].values():self.assertEqual(set(value['labels']),{'0','1'})

    def test_correction_keeps_original_serialized_role_sha256(self):
        old=copy.deepcopy(self.role_record)
        for value in old['counts'].values():value['labels']={int(k):v for k,v in value['labels'].items()}
        old=sealed({k:v for k,v in old.items() if k!='sha256'})
        self.assertEqual(old['sha256'],self.role_record['sha256'])
        self.assertNotEqual(old,read_sealed(self.protocol/'data_roles.json'))

    def test_repair_archives_original_bytes_keeps_roles_and_requires_new_preflight(self):
        old,new,pref=self.old_preflight();roles_bytes=(self.protocol/'data_roles.json').read_bytes()
        original_plan=(self.protocol/'development/plan.json').read_bytes()
        original_pref=(self.protocol/'development/preflight.json').read_bytes()
        result=registry.repair_preflight(self.cfg,self.base,'development')
        self.assertEqual(result['status'],'applied_requires_fresh_preflight')
        self.assertEqual(read_sealed(self.protocol/'development/plan.json'),new)
        self.assertEqual((self.protocol/'data_roles.json').read_bytes(),roles_bytes)
        self.assertEqual((self.protocol/'development/preflight.json').read_bytes(),original_pref)
        intent=read_sealed(next((self.protocol/'metadata_repairs').glob('*/intent.json')))
        self.assertEqual(intent['original_files']['development/plan.json']['original_utf8'].encode('utf8'),original_plan)
        self.assertEqual(intent['original_files']['development/preflight.json']['original_utf8'].encode('utf8'),original_pref)
        self.assertEqual(registry.repair_preflight(self.cfg,self.base,'development'),result)
        with self.assertRaisesRegex(ValueError,'preflight'):_authorized(self.cfg,self.base,'development')
        # Exercise the normal metadata authorization after a new fixture-only
        # preflight receipt. Actual environment checks remain researcher work.
        fresh=sealed({**{k:v for k,v in pref.items() if k!='sha256'},
            'numerical_sha256':new['numerical_sha256'],'plan_sha256':new['sha256']})
        write_json(self.protocol/'development/preflight.json',fresh)
        self.assertEqual(_authorized(self.cfg,self.base,'development')[0],new)

    def test_repair_refuses_existing_run_directory(self):
        self.old_preflight();(self.protocol/'development/A0__seed_7').mkdir()
        before=file_hash(self.protocol/'development/plan.json')
        with self.assertRaisesRegex(ValueError,'Run directories'):registry.repair_preflight(self.cfg,self.base,'development')
        self.assertEqual(file_hash(self.protocol/'development/plan.json'),before)
        self.assertFalse((self.protocol/'metadata_repairs').exists())

    def test_repair_refuses_checkpoint_even_outside_run_directory(self):
        self.old_preflight();(self.protocol/'retained.pt').write_bytes(b'unit-test marker; not model weights')
        with self.assertRaisesRegex(ValueError,'artifacts'):registry.repair_preflight(self.cfg,self.base,'development')
        self.assertFalse((self.protocol/'metadata_repairs').exists())

    def test_repair_refuses_changed_configuration(self):
        self.old_preflight();self.cfg['geometry']['radius']=.3
        with self.assertRaisesRegex(ValueError,'protocol changed'):registry.repair_preflight(self.cfg,self.base,'development')
        self.assertFalse((self.protocol/'metadata_repairs').exists())

    def test_repair_refuses_additional_numerical_source_change(self):
        self.old_preflight();changed=copy.deepcopy(source_manifest())
        changed['files']['src/diverge_v2/geometry.py']='0'*64
        changed['numerical_sha256']=digest(changed['files'])
        with patch.object(registry,'source_manifest',return_value=changed):
            with self.assertRaisesRegex(ValueError,'exceed'):registry.repair_preflight(self.cfg,self.base,'development')
        self.assertFalse((self.protocol/'metadata_repairs').exists())

    def test_repair_rejects_corrupt_source_inventory(self):
        self.old_preflight();path=self.protocol/'source_manifests'/(registry._ROLE_JSON_SOURCE+'.json')
        inventory=json.loads(path.read_text(encoding='utf8'));inventory['files']['src/diverge_v2/data.py']='0'*64
        write_json(path,inventory)
        with self.assertRaisesRegex(ValueError,'inventory is invalid'):registry.repair_preflight(self.cfg,self.base,'development')

    def test_repair_can_finish_after_interruption_between_plan_and_receipt(self):
        self.old_preflight();original=registry.write_immutable
        def interrupt(path,value):
            if Path(path).name=='receipt.json':raise RuntimeError('fixture interruption after plan publication')
            return original(path,value)
        with patch.object(registry,'write_immutable',side_effect=interrupt):
            with self.assertRaisesRegex(RuntimeError,'fixture interruption'):registry.repair_preflight(self.cfg,self.base,'development')
        result=registry.repair_preflight(self.cfg,self.base,'development')
        self.assertEqual(result['status'],'applied_requires_fresh_preflight')

    def test_cli_exposes_only_explicit_repair_action(self):
        from diverge_v2.cli import main
        with patch.object(registry,'repair_preflight',return_value={'status':'smoke_metadata_dispatch'}) as operation:
            self.assertEqual(main(['repair-preflight','--phase','development','--config','config/diverge_v2_mirage_news.yaml']),0)
        self.assertEqual(operation.call_args.args[2],'development')
        with self.assertRaisesRegex(ValueError,'unstarted development'):
            registry.repair_preflight(self.cfg,self.base,'core')


if __name__=='__main__':unittest.main()
