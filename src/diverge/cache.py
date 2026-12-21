"""Pinned encoder cache checks and downloads."""
from __future__ import annotations

import json
import re
import sys

import copy

import json

from pathlib import Path

from diverge.records import file_hash

def cached_encoders(base):
    from huggingface_hub import try_to_load_from_cache
    from diverge.config import path_of
    from diverge.encoders import load_processors
    model=base['model'];cache=str(path_of(model['cache_dir']));records={}
    for modality in ('text','vision'):
        repo,revision=model[modality+'_id'],model[modality+'_revision']
        def cached(name):
            value=try_to_load_from_cache(repo,name,cache_dir=cache,revision=revision)
            return Path(value) if isinstance(value,str) and Path(value).is_file() else None
        config=cached('config.json')
        if config is None:raise FileNotFoundError(f'Pinned {repo}@{revision} config absent from {cache}; populate the cache on Vast.ai first')
        files=[config];weights=None
        for name in ('model.safetensors','pytorch_model.bin','model.safetensors.index.json','pytorch_model.bin.index.json'):
            weights=cached(name)
            if weights is not None:break
        if weights is None:raise FileNotFoundError(f'Pinned {repo}@{revision} weights absent from {cache}')
        files.append(weights)
        if weights.name.endswith('.index.json'):
            index=json.loads(weights.read_text(encoding='utf8'))
            for name in sorted(set(index['weight_map'].values())):
                shard=cached(name)
                if shard is None:raise FileNotFoundError('Missing cached weight shard: '+name)
                files.append(shard)
        records[modality]={'repo_id':repo,'revision':revision,
            'files':{str(p):{'bytes':p.stat().st_size,'sha256':file_hash(p)} for p in files}}
    local=copy.deepcopy(base);local['model']['local_files_only']=True
    load_processors(local)
    return {'status':'cached_pins_and_processors_available','encoders':records,
        'downloads':0,'pretrained_model_forward_executed':False,
        'real_encoder_CUDA_smoke':'pending_separate_researcher_check'}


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
    from diverge.config import path_of
    if check is None:
        check = cached_encoders
    try:
        result=check(base)
        return {'status':'already_cached','downloads':0,'validation':result}
    except OSError:
        pass
    if api is None:
        from huggingface_hub import HfApi, hf_hub_download, snapshot_download, try_to_load_from_cache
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


def cache_benchmark(path):
    from .config import read_config
    from .runtime import remote_only

    if not sys.platform.startswith('linux'):
        raise RuntimeError('Use the Vast Linux environment to populate the encoder cache')
    remote_only()
    return populate(read_config(path))
