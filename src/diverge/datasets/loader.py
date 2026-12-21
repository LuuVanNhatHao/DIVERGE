"""Torch dataset backed by prepared manifests, strict image decode."""
from __future__ import annotations
import logging
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset, DataLoader
from diverge.datasets.io import read_jsonl
from diverge.config import dataset_path, num_workers, validate_data_paths, CLEAN_MM_PROTOCOL
from diverge.execution import worker_seed, resolve_device
from diverge.datasets.schema import label_index, validate_records


class ImageTextDataset(Dataset):
    def __init__(self,cfg:dict,split:str,tokenizer,image_processor):
        self.cfg=cfg;self.split=split;self.tokenizer=tokenizer
        self.processor=image_processor
        validate_data_paths(cfg)
        if split not in cfg['data']['required_splits']:raise ValueError(f'Unknown configured split: {split!r}')
        logging.info('Loading and validating %s manifest',split)
        manifest=dataset_path(cfg,str(dataset_path(cfg,cfg['data']['prepared_dir'])/f'{split}.jsonl'),f'{split} manifest')
        self.rows=read_jsonl(manifest)
        validate_records(self.rows,cfg,split)
        if cfg['data'].get('split_protocol','official')==CLEAN_MM_PROTOCOL:
            from diverge.datasets.cleaning import validate_clean_preparation
            validate_clean_preparation(cfg,rows=self.rows,split=split)

    @classmethod
    def from_reviewed_rows(cls, cfg, split, rows, tokenizer, image_processor):
        """Use an adapter's audited rows with the shared image/text preprocessing."""
        validate_data_paths(cfg)
        if split not in cfg['data']['required_splits'] or not rows:
            raise ValueError(f'Unsupported or empty reviewed split: {split}')
        dataset = cls.__new__(cls)
        dataset.cfg, dataset.split, dataset.rows = cfg, split, rows
        dataset.tokenizer, dataset.processor = tokenizer, image_processor
        return dataset

    def __len__(self):return len(self.rows)

    def __getitem__(self,index):
        return self.get_item(index)

    def get_item(self,index,*,image_transform=None):
        """Optional raw RGB transformation for explicitly configured evaluations."""
        item=self.rows[index]
        px=self._image(item,image_transform)
        encoded=self.tokenizer(item['text'],max_length=self.cfg['model']['text_max_length'],
                               truncation=True,padding='max_length',return_tensors='pt')
        expected=(1,self.cfg['model']['text_max_length'])
        for key in ('input_ids','attention_mask'):
            if key not in encoded or tuple(encoded[key].shape)!=expected:
                raise ValueError(f'Tokenizer {key} must have shape {expected} for {item["id"]}')
        if encoded['input_ids'].dtype not in (torch.int32,torch.int64):
            raise ValueError(f'Tokenizer input_ids must contain integers for {item["id"]}')
        if not ((encoded['attention_mask']==0)|(encoded['attention_mask']==1)).all():
            raise ValueError(f'Tokenizer attention_mask must contain only 0/1 for {item["id"]}')
        return {'input_ids':encoded['input_ids'][0], 'attention_mask':encoded['attention_mask'][0],
                'pixel_values':px,
                'labels':torch.tensor(label_index(item['label'],self.cfg['data']['labels']),dtype=torch.long),
                'id':str(item['id'])}

    def _image(self,item,image_transform):
        path=dataset_path(self.cfg,item['image_path'],f'image {item["id"]}')
        try:
            with Image.open(path) as im:
                image=ImageOps.exif_transpose(im).convert('RGB')
                if image_transform is not None:
                    image=image_transform(image)
                    if not isinstance(image,Image.Image) or image.mode!='RGB':
                        raise ValueError('Evaluation image transformation must return a PIL RGB image')
                size=int(self.cfg['model']['image_size'])
                # Explicit YAML size, with shape assertion so processor cannot silently override it.
                # The configured processor performs its published resize/resampling.
                px=self.processor(images=image,return_tensors='pt')['pixel_values'][0]
                if px.ndim!=3 or tuple(px.shape)!=(3,size,size):
                    raise ValueError(f'Preprocessor emitted {tuple(px.shape[-2:])}, YAML image_size={size}. '
                                     'Use a matching image processor/backbone configuration.')
                if not px.is_floating_point() or not torch.isfinite(px).all():
                    raise ValueError('Image processor must produce finite floating-point pixels')
        except Exception as exc:
            raise RuntimeError(f'Image decode failed for {item["id"]}: {path}') from exc
        return px


def make_loader(cfg:dict,split:str,tokenizer,processor,train:bool):
    ds=ImageTextDataset(cfg,split,tokenizer,processor)
    return loader_from_dataset(cfg,ds,train)


def loader_from_dataset(cfg,ds,train):
    """Reuse a validated dataset after hardware batch calibration."""
    nw=num_workers(cfg)
    selected=cfg['training']['batch_size'] if train else cfg['training']['eval_batch_size']
    # The engine rebuilds this seed loader after CUDA calibration. Standalone
    # loader callers and CPU smoke tests get the bounded YAML seed size.
    batch_size=cfg['training']['cpu_batch_size'] if selected=='auto' else selected
    opts={'batch_size':batch_size,
          'shuffle':train,'num_workers':nw,'pin_memory':bool(cfg['training']['pin_memory'] and resolve_device(cfg).type=='cuda'),
          'worker_init_fn':worker_seed,'drop_last':False}
    if nw>0:
        opts['prefetch_factor']=cfg['training']['prefetch_factor']
        opts['persistent_workers']=cfg['training']['persistent_workers']
    logging.info('DataLoader %s | samples=%d | workers=%d | pin=%s | prefetch=%s | persistent=%s',
                 getattr(ds,'split',type(ds).__name__),len(ds),nw,opts['pin_memory'],opts.get('prefetch_factor'),opts.get('persistent_workers',False))
    return DataLoader(ds,**opts)
