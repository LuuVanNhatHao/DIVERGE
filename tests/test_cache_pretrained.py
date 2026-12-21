"""Metadata-only cache tests; no network, weights, model or optimizer."""
from __future__ import annotations
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from diverge.cache import cache_benchmark, populate, selected_weights


class CachePreparationTests(unittest.TestCase):
    def setUp(self):
        directory=ROOT/'outputs/tmp_direction';directory.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=directory);self.root=Path(self.temp.name)
    def tearDown(self):self.temp.cleanup()
    def test_complete_cache_avoids_network(self):
        network=Mock(side_effect=AssertionError('network must not run'))
        result=populate({},api=network,check=lambda _: {'status':'cached'})
        self.assertEqual(result['downloads'],0);network.assert_not_called()
    def test_cached_bin_does_not_download_duplicate_safetensors(self):
        path=self.root/'pytorch_model.bin';path.write_bytes(b'synthetic bytes, not weights')
        result=selected_weights({'model.safetensors','pytorch_model.bin'},
            lambda n:path if n=='pytorch_model.bin' else None,Mock(side_effect=AssertionError()))
        self.assertEqual(result,{'pytorch_model.bin'})
    def test_uncached_prefers_single_safe_format(self):
        self.assertEqual(selected_weights({'model.safetensors','pytorch_model.bin'},lambda _:None,Mock()),{'model.safetensors'})
    def test_sharded_format_requests_all_shards(self):
        path=self.root/'index.json';path.write_text(json.dumps({'weight_map':{'a':'model-1.safetensors','b':'model-2.safetensors'}}))
        names={'model.safetensors.index.json','model-1.safetensors','model-2.safetensors'}
        self.assertEqual(selected_weights(names,lambda _:None,lambda _:path),names)
    def test_missing_weights_are_an_error(self):
        with self.assertRaises(FileNotFoundError):selected_weights({'config.json'},lambda _:None,Mock())
    def test_local_download_is_blocked(self):
        with patch('diverge.cache.sys.platform','win32'),self.assertRaises(RuntimeError):
            cache_benchmark('config/mirage_news.yaml')
    def test_population_uses_pins_and_whitelists_only_one_format(self):
        check=Mock(side_effect=[FileNotFoundError('empty cache'),{'status':'cached'}]);snap=Mock()
        api=Mock();api.list_repo_files.return_value=['config.json','tokenizer.json','model.safetensors','pytorch_model.bin','tf_model.h5']
        settings={'model':{'cache_dir':str(self.root),'text_id':'test/text','vision_id':'test/vision','text_revision':'a'*40,'vision_revision':'b'*40}}
        populate(settings,api=api,snapshot=snap,cached=lambda *a,**k:None,fetch=Mock(),check=check)
        self.assertEqual(snap.call_count,2)
        for call in snap.call_args_list:
            self.assertIn('model.safetensors',call.kwargs['allow_patterns'])
            self.assertNotIn('pytorch_model.bin',call.kwargs['allow_patterns'])
            self.assertNotIn('tf_model.h5',call.kwargs['allow_patterns'])


if __name__=='__main__':unittest.main()
