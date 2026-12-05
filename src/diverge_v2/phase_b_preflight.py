"""Cache-only production checks; never request or download pretrained files."""
import copy
import json
from pathlib import Path

from .provenance import file_hash


def cached_encoders(base):
    from huggingface_hub import try_to_load_from_cache
    from bmrga.utils.config import path_of
    from bmrga.models.encoders import load_processors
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
