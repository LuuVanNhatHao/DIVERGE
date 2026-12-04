"""Bounded authentic-schema fixtures; never imported by production model logic."""
from __future__ import annotations

import copy
from contextlib import contextmanager
import io
import json
import tempfile
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

from diverge_v2_helpers import ROOT,configuration,encoders
from diverge_v2.config import load,validate
from diverge_v2.model import DIVERGEv2,principal_variant
from diverge_v2.registry import build_plan
from diverge_v2.provenance import sealed,digest,root_of,source_manifest,config_identity
from bmrga.data.prepare import prepare_dataset


class Tokenizer:
    def __call__(self,text,*,max_length,**kwargs):
        tokens=[1+ord(char)%30 for char in text[:max_length]]
        return {'input_ids':torch.tensor([tokens+[0]*(max_length-len(tokens))]),
                'attention_mask':torch.tensor([[1]*len(tokens)+[0]*(max_length-len(tokens))])}


class Processor:
    def __call__(self,*,images,return_tensors):
        array=np.asarray(images.resize((8,8)),dtype=np.float32).copy()/255
        return {'pixel_values':torch.from_numpy(array).permute(2,0,1)[None]}


@contextmanager
def isolated_directory(dataset):
    parent=ROOT/'data'/dataset;created=not parent.exists();parent.mkdir(parents=True,exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix='.v2-pipeline-',dir=parent) as directory:yield Path(directory)
    finally:
        if created and not any(parent.iterdir()):parent.rmdir()


def fixture(directory,dataset):
    tiny,tinybase=configuration()
    cfg,base=load('config/diverge_v2_'+dataset+'.yaml')
    for field in ('geometry','evidence','solver'):cfg[field]=copy.deepcopy(tiny[field])
    for field in ('model','training','logging'):base[field]=copy.deepcopy(tinybase[field])
    cfg['execution']['require_cuda']=False;cfg['protocol_id']='bounded_fixture'
    cfg['output_root']=str(directory/'outputs')
    cfg['roles'].update(fractions={'fit':.2,'reliability_fit':.2,'calibration':.4,'development':.2},auxiliary_views=['clean'])
    for stage in cfg['training']['stages'].values():stage['epochs']=1
    cfg['calibration']['minimum_samples']=2
    cfg['diagnostics'].update(reference_samples=2,max_cached_samples=32,solver_steps=[0,1,3])
    cfg['statistics']['bootstrap_iterations']=8
    raw=directory/'raw';raw.mkdir(parents=True)
    base['data'].update(root=str(directory),raw_dir=str(raw),prepared_dir=str(directory/'prepared'),
        image_dir=str(directory/'prepared/images'),prepare_log=str(directory/'prepared/preparation.log'),
        max_samples_per_split=None)
    base['training']['threshold'].update(num_steps=5)
    if dataset=='mirage_news':base['data']['parquet_dir']=str(raw)
    else:base['data'].update(raw_json=str(raw/'train_test_splited_data.json'),extracted_image_root=str(raw),
        image_search_roots=[str(raw)],archives=[],auto_extract_archives=False)
    base['project'].update(output_dir=str(directory/'outputs'),run_name='fixture')
    rng=np.random.default_rng(76);metadata={'fixture_source':{}};total=0
    for split in base['data']['required_splits']:
        rows=[];count=10 if split=='train' else 2
        for index in range(count):
            image=Image.fromarray(rng.integers(0,256,(8,8,3),dtype=np.uint8))
            buffer=io.BytesIO();image.save(buffer,format='PNG')
            text=f'{dataset} {split} item {index} '+str(rng.integers(0,2**31))
            label=index%2
            if dataset=='mirage_news':rows.append({'image':{'bytes':buffer.getvalue(),'path':None},'text':text,'label':label})
            else:
                image_path=raw/f'{split}_{index}.png';image.save(image_path)
                rows.append({'id':f'{split}_{index}','source':'fixture_source','text':{'original':text},
                    'image':{'original':[str(image_path)]},'label':1-label})
            total+=1
        if dataset=='mirage_news':pq.write_table(pa.Table.from_pylist(rows),raw/(split+'-00000.parquet'))
        else:metadata['fixture_source'][split]=rows
    if dataset=='mm_health':Path(base['data']['raw_json']).write_text(json.dumps(metadata),encoding='utf8')
    manifests=prepare_dataset(base);validate(cfg,base,smoke=True)
    assert len(manifests['train'])==10 and {r['label'] for r in manifests['train']}=={0,1}
    plan=build_plan(cfg,base,'core',candidate=principal_variant(cfg))
    plan.update(mechanism='diverge_v2',evidence_status='smoke',selection_lock_sha256=digest({'fixture_not_researcher_selection':True}),
        config_sha256=config_identity(cfg,base),numerical_sha256=source_manifest()['numerical_sha256'],
        training_budget=cfg['training'],role_policy=cfg['roles'],statistics=cfg['statistics'])
    plan=sealed(plan);item=next(r for r in plan['runs'] if r['arm']=='B8' and r['seed']==42)
    torch.manual_seed(42)
    model=DIVERGEv2(cfg,base,item['variant'],encoders=encoders(base))
    return cfg,base,manifests,plan,item,model,total
