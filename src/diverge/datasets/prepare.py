"""Official-data adapters. Never infer missing labels or manufacture test splits."""
from __future__ import annotations
import io
import hashlib
import json
import logging
import os
import stat
import zipfile
import zlib
import yaml
from collections import deque
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile
from PIL import Image, ImageOps
from diverge.config import dataset_path, validate_data_paths, CLEAN_MM_PROTOCOL
from diverge.datasets.io import write_jsonl, dump_yaml
from diverge.execution import progress
from diverge.datasets.schema import label_index, validate_records, cross_split_check, mm_article_identity


def _write_image(image,where:Path,format_name:str,quality:int,cfg:dict)->None:
    where=dataset_path(cfg,str(where),'processed image')
    where.parent.mkdir(parents=True,exist_ok=True)
    if isinstance(image,bytes): source=io.BytesIO(image)
    elif isinstance(image,(str,Path)): source=dataset_path(cfg,str(image),'source image')
    elif isinstance(image,dict):
        source=io.BytesIO(image['bytes']) if image.get('bytes') is not None else image.get('path')
        if isinstance(source,str):source=dataset_path(cfg,source,'embedded source image')
    elif isinstance(image,Image.Image):source=image
    else:raise ValueError(f'Unsupported image storage type: {type(image)}')
    if source is None:raise ValueError('Image missing both bytes and path')
    with Image.open(source) if not isinstance(source,Image.Image) else source as im:
        im=ImageOps.exif_transpose(im).convert('RGB')
        im.save(where,format=format_name,quality=quality)


def prepare_mirage(cfg:dict)->dict[str,list[dict]]:
    import pyarrow.parquet as pq
    folder=dataset_path(cfg,cfg['data']['parquet_dir'],'data.parquet_dir')
    targets=cfg['data']['required_splits']
    out={}
    for split in targets:
        logging.info('Preparing MiRAGeNews split %s',split)
        paths=[dataset_path(cfg,str(p),'Parquet shard') for p in sorted(folder.glob(f'{split}-*.parquet'))]
        if not paths:raise FileNotFoundError(f'MiRAGeNews {split}: parquet shards missing in {folder}. Download official split names.')
        records=[]
        max_samples=cfg['data']['max_samples_per_split']
        total=sum(pq.ParquetFile(p).metadata.num_rows for p in paths)
        if max_samples:total=min(int(max_samples),total)
        bar=progress(None,cfg,total=total,desc=f'Parse and process images {split}',unit='item')
        for filename in paths:
            pf=pq.ParquetFile(filename)
            if not {'image','text','label'}.issubset(pf.schema_arrow.names):
                raise ValueError(f'MiRAGeNews shard missing published image/text/label fields: {filename}')
            row_number=0
            batch_size=min(cfg['data']['parquet_batch_size'],max_samples) if max_samples else cfg['data']['parquet_batch_size']
            for batch in pf.iter_batches(batch_size=batch_size,columns=['image','text','label']):
                for row in batch.to_pylist():
                    if len(records)>=total:break
                    if type(row['label']) is not int or row['label'] not in (0,1):
                        raise ValueError(f'MiRAGeNews requires published integer label 0/1: {filename} row {row_number}')
                    label=row['label']
                    item_id=f'{split}-{len(records):06d}'
                    target=dataset_path(cfg,cfg['data']['image_dir'])/split/f'{item_id}.jpg'
                    image=row['image']
                    if isinstance(image,dict) and image.get('bytes') is None and isinstance(image.get('path'),str):
                        image={**image,'path':str(dataset_path(cfg,str(filename.parent/image['path']),'Parquet image reference'))}
                    _write_image(image,target,cfg['data']['image_format'],cfg['data']['image_quality'],cfg)
                    records.append({'id':item_id,'text':row['text'],'image_path':str(target),
                                    'label':label,'split':split,
                                    'source_shard':str(filename.relative_to(dataset_path(cfg,cfg['data']['root']))),
                                    'source_row':row_number,'source_label':row['label']})
                    row_number+=1
                    bar.update(1)
                if len(records)>=total:break
            if len(records)>=total:break
        bar.close()
        validate_records(records,cfg,split)
        logging.info('Prepared %s: %d',split,len(records))
        out[split]=records
    return out


def _extract_zips(cfg:dict)->None:
    if not cfg['data'].get('auto_extract_archives',False):return
    if cfg['data']['max_samples_per_split'] is not None:
        raise ValueError('Archive extraction is disabled in smoke mode; use tiny pre-extracted fixtures to avoid full-archive extraction')
    root=dataset_path(cfg,cfg['data']['extracted_image_root'])
    for archive in cfg['data']['archives']:
        src=dataset_path(cfg,archive,'archive')
        if not src.is_file():raise FileNotFoundError(f'Expected MM-Health archive: {src}')
        logging.info('Extracting MM-Health archive %s',src)
        dest=root/src.stem;dest.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(src) as z:
            members=[i for i in z.infolist() if not i.is_dir()]
            destinations={};seen=set()
            for member in progress(members,cfg,desc=f'Validate archive paths {src.name}',unit='file'):
                name=member.filename.replace('\\','/')
                out=(dest/name).resolve()
                if PureWindowsPath(name).drive or not out.is_relative_to(dest.resolve()) or stat.S_ISLNK(member.external_attr>>16):
                    raise ValueError(f'Unsafe zip member: {member.filename}')
                dataset_path(cfg,str(out),'archive member')
                normalized=os.path.normcase(str(out))
                if normalized in seen:raise ValueError(f'Duplicate archive destination: {member.filename}')
                seen.add(normalized);destinations[member.filename]=out
            for member in progress(members,cfg,desc=f'Extract {src.name}',unit='file'):
                out=destinations[member.filename]
                out.parent.mkdir(parents=True,exist_ok=True)
                if out.exists():
                    crc=0
                    with out.open('rb') as existing:
                        for chunk in iter(lambda:existing.read(cfg['data']['metadata_read_chunk_bytes']),b''):
                            crc=zlib.crc32(chunk,crc)
                    if out.stat().st_size!=member.file_size or crc!=member.CRC:
                        raise ValueError(f'CRC mismatch for existing extracted member: {out}')
                    continue
                temporary=None
                try:
                    with z.open(member) as origin, NamedTemporaryFile(dir=out.parent,suffix='.extracting',delete=False) as target:
                        temporary=Path(target.name)
                        for chunk in iter(lambda:origin.read(cfg['data']['metadata_read_chunk_bytes']),b''):
                            target.write(chunk)
                    temporary.replace(out)
                finally:
                    if temporary is not None and temporary.exists():temporary.unlink()


def _records_with_splits(data):
    """Only infer a split from explicit keys or fields, never randomize test rows."""
    split_names={'train':'train','training':'train','val':'validation','valid':'validation',
                 'validation':'validation','dev':'validation','test':'test','testing':'test'}
    queue=deque([(data,None,False,[])])
    while queue:
        node,split,record_expected,source_path=queue.popleft()
        if record_expected and not isinstance(node,dict):
            raise ValueError(f'MM-Health {split} list entries must be article mappings')
        if isinstance(node,list):
            queue.extend((sub,split,split is not None,source_path+[index]) for index,sub in enumerate(node))
        elif isinstance(node,dict):
            if record_expected or any(k in node for k in ('text','image','label','id','split','set')):
                missing=[k for k in ('text','image','label','id') if k not in node]
                if missing:raise ValueError(f'MM-Health record is missing fields: {missing}')
                identified=[]
                if split is not None:identified.append(split)
                for field in ('split','set'):
                    if field in node:
                        current=split_names.get(str(node[field]).strip().lower())
                        if current is None:raise ValueError(f'Unknown MM-Health {field}: {node[field]!r}')
                        identified.append(current)
                if not identified:raise ValueError('MM-Health sample has no identifiable official train/val/test split')
                if len(set(identified))!=1:raise ValueError(f'Conflicting MM-Health split declarations for {node["id"]!r}: {identified}')
                if '_source_metadata_path' in node:raise ValueError('Reserved adapter provenance key in source metadata')
                yield identified[0],{**node,'_source_metadata_path':source_path}
                continue
            for name,value in node.items():
                identified=split_names.get(str(name).strip().lower())
                if identified and split and identified!=split:
                    raise ValueError(f'Conflicting nested MM-Health splits: {split} / {identified}')
                if isinstance(value,(dict,list)):
                    queue.append((value,identified if identified else split,False,source_path+[name]))


def _pick_variant(value,variant:str,kind:str,index:int=0):
    if not isinstance(value,dict):raise ValueError(f'{kind} requires the published nested variant mapping')
    if variant not in value:raise ValueError(f'{kind} variant {variant!r} missing; available={list(value)}')
    value=value[variant]
    if isinstance(value,list):
        if kind!='image':raise ValueError(f'{kind} must be a scalar string after variant selection')
        if not 0<=index<len(value):raise ValueError(f'image_index={index} outside image list of length {len(value)}')
        value=value[index]
    elif kind=='image' and index!=0:
        raise ValueError('image_index must be 0 for a scalar image path')
    if not isinstance(value,str) or not value.strip():raise ValueError(f'Invalid {kind}: {str(value)[:120]}')
    return value


def _mm_label(value,cfg:dict)->int:
    """Never assume numeric MM-Health labels use our configured class order."""
    if isinstance(value,bool):raise ValueError('Boolean MM-Health label is ambiguous')
    # Named normalized classes already have explicit semantics; the audited
    # numeric source mapping does not invalidate these schema-valid strings.
    if isinstance(value,str) and value.strip().lower() in {name.lower() for name in cfg['data']['labels']}:
        return label_index(value,cfg['data']['labels'])
    mapping=cfg['data']['raw_label_mapping']
    if mapping is not None:
        key=str(value)
        if key not in mapping:raise ValueError(f'MM-Health raw_label_mapping has no entry for {key!r}')
        return label_index(mapping[key],cfg['data']['labels'])
    if isinstance(value,int) or (isinstance(value,str) and value.strip().lstrip('+-').isdigit()):
        raise ValueError('Numeric MM-Health labels require an audited data.raw_label_mapping in YAML')
    return label_index(value,cfg['data']['labels'])


def _mm_source_group(node):
    """Use an explicit source field consistent with metadata ancestry."""
    split_aliases={'train','training','val','valid','validation','dev','test','testing'}
    ancestry=[part for part in node['_source_metadata_path']
              if isinstance(part,str) and part.strip().lower() not in split_aliases]
    declared=node.get('source')
    if declared is not None:
        if not isinstance(declared,str) or not declared.strip():
            raise ValueError('MM-Health source must be a nonempty source-group string')
        if ancestry and declared not in ancestry:
            raise ValueError(f'MM-Health source {declared!r} conflicts with metadata ancestry {ancestry!r}')
        return declared
    if not ancestry:
        raise ValueError('MM-Health article has no explicit source group for its source-local ID')
    return ancestry[-1]


def _resolve_mm_image(value:str,raw:Path,extracted:Path,by_basename:dict[str,list[Path]],cfg:dict|None=None)->Path:
    if cfg is None:raise ValueError('MM image resolution requires YAML configuration for dataset path confinement')
    raw_path=Path(value)
    if raw_path.is_absolute():
        candidate=dataset_path(cfg,value,'MM source image')
        if not candidate.is_relative_to(raw.resolve()):raise ValueError('MM source images must remain in data.raw_dir')
        if candidate.is_file():return candidate
        raise FileNotFoundError(f'MM-Health source image does not exist: {value}')
    if PureWindowsPath(value).drive or '..' in value.replace('\\','/').split('/'):
        raise ValueError(f'Unsafe MM-Health image reference: {value}')
    matches=set()
    for configured_root in cfg['data']['image_search_roots']:
        root=dataset_path(cfg,configured_root,'MM image search root')
        candidate=(root/raw_path).resolve()
        if candidate.is_file() and candidate.is_relative_to(root):
            matches.add(dataset_path(cfg,str(candidate),'MM resolved image'))
    if len(matches)==1:return matches.pop()
    if len(matches)>1:raise ValueError(f'Ambiguous exact MM-Health image reference: {value}: {sorted(map(str,matches))}')
    if not cfg['data']['allow_basename_fallback']:
        raise FileNotFoundError(f'MM-Health image reference not found under YAML search roots: {value}; basename fallback is disabled')
    matches={dataset_path(cfg,str(p),'MM basename candidate') for p in by_basename.get(raw_path.name,[])}
    if len(matches)==1:
        resolved=matches.pop()
        logging.warning('Explicit basename fallback used for %s -> %s; verify pairing before a protocol claim',value,resolved)
        return resolved
    if len(matches)>1:raise ValueError(f'Ambiguous image basename {raw_path.name}: {len(matches)} candidates. Fix dataset paths.')
    raise FileNotFoundError(f'MM-Health image path not resolved: {value}. Extract archives or fix YAML roots.')


def prepare_mm_health(cfg:dict)->dict[str,list[dict]]:
    raw=dataset_path(cfg,cfg['data']['raw_dir'])
    source=dataset_path(cfg,cfg['data']['raw_json'])
    if not source.is_file():
        raise FileNotFoundError(f'Official MM-Health split metadata missing: {source}. Obtain from Hugging Face.')
    if cfg['data']['max_samples_per_split'] is not None and source.stat().st_size>cfg['data']['max_smoke_metadata_bytes']:
        raise ValueError('MM-Health metadata exceeds the smoke size budget; use a separate tiny schema-valid fixture, without editing official metadata')
    _extract_zips(cfg)
    logging.info('Parsing MM-Health JSON metadata: %s',source)
    def unique_object(pairs):
        result={}
        for key,value in pairs:
            if key in result:raise ValueError(f'Duplicate MM-Health JSON key: {key!r}')
            result[key]=value
        return result
    chunks=[]
    with source.open('rb') as handle, progress(None,cfg,total=source.stat().st_size,desc='Parse metadata bytes',unit='B',unit_scale=True) as bar:
        for chunk in iter(lambda:handle.read(cfg['data']['metadata_read_chunk_bytes']),b''):
            chunks.append(chunk);bar.update(len(chunk))
    metadata_bytes=b''.join(chunks)
    metadata_sha256=hashlib.sha256(metadata_bytes).hexdigest()
    content=json.loads(metadata_bytes,object_pairs_hook=unique_object)
    del chunks,metadata_bytes
    extracted=dataset_path(cfg,cfg['data']['extracted_image_root'])
    by_basename={}
    logging.info('MM-Health pairing=%s, text=%s, image=%s, image_index=%s; this is a restricted protocol',
                 cfg['data']['pairing_protocol'],cfg['data']['text_variant'],cfg['data']['image_variant'],cfg['data']['image_index'])
    if cfg['data']['allow_basename_fallback'] and extracted.is_dir():
        logging.info('Indexing extracted MM-Health image paths: %s',extracted)
        for p in progress(extracted.rglob('*'),cfg,desc='Index MM-Health images',unit='path'):
            if p.is_file():by_basename.setdefault(p.name,[]).append(dataset_path(cfg,str(p),'indexed MM image'))
    # Accept a strict single image/text variant, no accidental multiple samples per article.
    out={name:[] for name in cfg['data']['required_splits']}
    counters={name:0 for name in out}
    seen_ids={name:set() for name in out}
    for split,node in progress(_records_with_splits(content),cfg,desc='Parse articles and process images',unit='article'):
        if split not in out:raise ValueError(f'MM-Health source split {split!r} is not in required_splits')
        maximum=cfg['data']['max_samples_per_split']
        if maximum and len(out[split])>=int(maximum):continue
        text=_pick_variant(node['text'],cfg['data']['text_variant'],'text')
        image=_pick_variant(node['image'],cfg['data']['image_variant'],'image',cfg['data']['image_index'])
        original_id=node['id']
        source_group=_mm_source_group(node)
        source_id=mm_article_identity(source_group,original_id)
        if source_id in seen_ids[split]:raise ValueError(f'Duplicate MM-Health source article id {source_id!r} in {split}')
        seen_ids[split].add(source_id)
        label=_mm_label(node['label'],cfg)
        image_source=_resolve_mm_image(image,raw,extracted,by_basename,cfg=cfg)
        item_id=source_id
        target=dataset_path(cfg,cfg['data']['image_dir'])/split/f'{split}-{counters[split]:07d}.jpg'
        counters[split]+=1
        _write_image(str(image_source),target,cfg['data']['image_format'],cfg['data']['image_quality'],cfg)
        out[split].append({'id':item_id,'text':text,'image_path':str(target),
                           'label':label,
                           'split':split,'source_id':source_id,
                           'source':str(node.get('source',source_group)),
                           'source_group':source_group,'original_id':original_id,
                           'text_variant':cfg['data']['text_variant'],
                           'image_variant':cfg['data']['image_variant'],
                           'image_index':cfg['data']['image_index'],
                           'source_label':node['label'],
                           'source_metadata_path':node['_source_metadata_path'],
                           'source_image_reference':image,
                           'source_image_path':str(image_source)})
        if maximum and all(len(rows)>=maximum for rows in out.values()):break
    for split,rows in out.items():
        # These are the complete official inputs, before clean protocol tags
        # and exclusions are constructed; all ordinary validation stays active.
        validate_records(rows,cfg,split,require_protocol=False)
        logging.info('Prepared MM-Health %s: %d samples',split,len(rows))
    if cfg['data'].get('split_protocol','official')==CLEAN_MM_PROTOCOL:
        from diverge.datasets.cleaning import clean_mm_splits
        out,audit=clean_mm_splits(out,cfg)
        audit['source_metadata']={'path':str(source),'sha256':metadata_sha256,
                                  'bytes':source.stat().st_size}
        audit['status']='selection_complete'
        # Persist the exhaustive selection audit before removing only images
        # generated for excluded rows by this fresh, guarded preparation.
        report=dataset_path(cfg,str(dataset_path(cfg,cfg['data']['prepared_dir'])/'cleaning_report.yaml'))
        logging.info('Saving clean input inventory, exclusion IDs/reasons and class counts: %s',report)
        dump_yaml(report,audit)
        kept_images={dataset_path(cfg,row['image_path']) for rows in out.values() for row in rows}
        image_root=dataset_path(cfg,cfg['data']['image_dir'])
        for exclusion in progress(audit['exclusions'],cfg,desc='Remove excluded generated images',unit='image'):
            image=dataset_path(cfg,exclusion['processed_image_path'],'excluded generated image')
            if not image.is_relative_to(image_root) or image==image_root:
                raise ValueError(f'Excluded image must remain in this preparation image directory: {image}')
            if image not in kept_images:
                image.unlink()
        for split,rows in out.items():
            validate_records(rows,cfg,split)
            logging.info('Clean MM-Health %s retained: %d samples',split,len(rows))
    return out


def prepare_dataset(cfg:dict)->dict[str,list[dict]]:
    # A failed rerun must never alter images referenced by an audited manifest.
    # Choose new output paths in YAML rather than overwriting an earlier preparation.
    validate_data_paths(cfg)
    prepared=dataset_path(cfg,cfg['data']['prepared_dir'])
    images=dataset_path(cfg,cfg['data']['image_dir'])
    logging.info('Checking preparation destinations before writing images or manifests')
    if next(prepared.glob('*.jsonl'),None) is not None or (images.exists() and next(images.iterdir(),None) is not None):
        raise FileExistsError('Prepared manifests or images already exist. Select fresh data.prepared_dir and data.image_dir in YAML; existing preparations are never overwritten.')
    kind=cfg['data']['dataset']
    if kind=='mirage_news':result=prepare_mirage(cfg)
    elif kind=='mm_health':result=prepare_mm_health(cfg)
    else:raise ValueError(f'Unsupported dataset adapter: {kind}')
    integrity=cross_split_check(result,cfg)
    logging.info('All configured split validations and leakage checks passed; publishing manifests')
    for split,rows in progress(result.items(),cfg,desc='Save audited manifests',unit='split'):
        write_jsonl(prepared/f'{split}.jsonl',progress(rows,cfg,desc=f'Write manifest {split}',unit='row',leave=False))
    dump_yaml(prepared/'integrity_report.yaml',integrity)
    logging.info('Saved paired-content integrity audit: %s',prepared/'integrity_report.yaml')
    if cfg['data'].get('split_protocol','official')==CLEAN_MM_PROTOCOL:
        report=prepared/'cleaning_report.yaml'
        audit=yaml.safe_load(report.read_text(encoding='utf8'))
        if (not isinstance(audit,dict) or audit.get('status')!='selection_complete'
                or audit.get('data_protocol')!=CLEAN_MM_PROTOCOL
                or audit.get('retained_counts')!={split:len(rows) for split,rows in result.items()}):
            raise ValueError('Clean selection report does not match the validated manifests')
        audit['status']='complete'
        dump_yaml(report,audit)
        logging.info('Clean report finalized after strict retained-split audit: %s',report)
    dump_yaml(prepared/'preparation_config.yaml',{'data':cfg['data']})
    logging.info('Saved preparation configuration for safe reuse: %s',prepared/'preparation_config.yaml')
    return result

def prepare_benchmark(cfg):
    """Prepare the configured splits or reuse a matching completed preparation."""
    from diverge.records import read_yaml

    data = cfg['data']
    prepared = dataset_path(cfg, data['prepared_dir'])
    identity = prepared/'preparation_config.yaml'
    if identity.is_file():
        if read_yaml(identity) != {'data': data}:
            raise ValueError('Prepared manifests use a different dataset profile')
        for split in data['required_splits']:
            if not (prepared/f'{split}.jsonl').is_file():
                raise FileNotFoundError(f'Prepared manifest missing for {split}')
        return {'dataset': data['dataset'], 'prepared_dir': str(prepared), 'reused': True}
    log = dataset_path(cfg, data['prepare_log'], 'data.prepare_log')
    log.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(log, encoding='utf8')],
                        force=True)
    rows = prepare_dataset(cfg)
    return {'dataset': data['dataset'], 'prepared_dir': str(prepared),
            'split_counts': {split: len(records) for split, records in rows.items()}, 'reused': False}
