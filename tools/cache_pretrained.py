"""Explicit researcher-side cache population; never called by training.

Usage: python tools/cache_pretrained.py config/diverge_mirage_news.yaml
Downloads pinned assets on Vast only; initializes no model or optimizer.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
METADATA={'config.json','generation_config.json','tokenizer.json','tokenizer_config.json',
    'special_tokens_map.json','added_tokens.json','spm.model','sentencepiece.bpe.model',
    'tokenizer.model','vocab.txt','vocab.json','merges.txt','preprocessor_config.json','processor_config.json'}
WEIGHTS=('model.safetensors','pytorch_model.bin','model.safetensors.index.json','pytorch_model.bin.index.json')


def selected_weights(available,cached,fetch_index):
    """Prefer a complete cached format, then one published format; never both."""
    def members(name,path):
        if not name.endswith('.index.json'):return {name}
        value=json.loads(Path(path).read_text(encoding='utf-8'))
        names=set(value['weight_map'].values())
        if not names or any(not isinstance(n,str) or Path(n).name!=n for n in names):
            raise ValueError('Malformed or unsafe weight index')
        return {name,*names}
    for name in WEIGHTS:
        path=cached(name)
        if path is not None:
            files=members(name,path)
            if all(cached(n) is not None for n in files):return files
    for name in WEIGHTS:
        if name in available:
            files=members(name,fetch_index(name)) if name.endswith('.index.json') else {name}
            if not files.issubset(available):raise ValueError('Pinned weight index references unpublished shards')
            return files
    raise FileNotFoundError('Pinned model has no supported PyTorch weight format')


def populate(base,*,api=None,snapshot=None,cached=None,fetch=None,check=None):
    from bmrga.utils.config import path_of
    if check is None:
        from diverge_v2.phase_b_preflight import cached_encoders
        check=cached_encoders
    try:
        result=check(base)
        return {'status':'already_cached','downloads':0,'validation':result}
    except OSError:
        pass
    if api is None:
        from huggingface_hub import HfApi,hf_hub_download,snapshot_download,try_to_load_from_cache
        api=HfApi();snapshot=snapshot_download;cached=try_to_load_from_cache;fetch=hf_hub_download
    model=base['model'];cache=str(path_of(model['cache_dir']));requests=[]
    for modality in ('text','vision'):
        repo,revision=model[modality+'_id'],model[modality+'_revision']
        if not re.fullmatch('[0-9a-f]{40}',revision):raise ValueError('Exact 40-character encoder revision required')
        available=set(api.list_repo_files(repo_id=repo,revision=revision))
        def lookup(name):
            value=cached(repo,name,cache_dir=cache,revision=revision)
            return Path(value) if isinstance(value,str) and Path(value).is_file() else None
        def index(name):return fetch(repo_id=repo,filename=name,revision=revision,cache_dir=cache)
        weights=selected_weights(available,lookup,index)
        files=sorted(weights|(METADATA&available))
        print(f'Populate pinned {modality} cache: {repo}@{revision} | one weight format | {cache}',flush=True)
        snapshot(repo_id=repo,revision=revision,cache_dir=cache,allow_patterns=files,max_workers=2)
        requests.append({'modality':modality,'repo_id':repo,'revision':revision,'requested_files':files})
    return {'status':'cached_pins_and_processors_available','cache':cache,'requests':requests,
            'validation':check(base),'model_forward_executed':False,'optimizer_steps':0}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('yaml_file')
    args=parser.parse_args(argv)
    if not sys.platform.startswith('linux'):
        raise RuntimeError('Pretrained cache population is researcher-executed on Vast/Linux, never on the local development machine')
    from bmrga.utils.config import read_config
    result=populate(read_config(args.yaml_file))
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0


if __name__=='__main__':raise SystemExit(main())
