"""Usage: python scripts/prepare_data.py config/mirage_news.yaml"""
from __future__ import annotations
import sys
import logging
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from bmrga.utils.config import read_config,dataset_path
from bmrga.utils.runtime import log
from bmrga.data.prepare import prepare_dataset


def main(config_path:str):
    cfg=read_config(config_path)
    # Preprocessing logs are data artifacts and stay within the YAML dataset root.
    log_path=dataset_path(cfg,cfg['data']['prepare_log'],'data.prepare_log')
    log_path.parent.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s | %(levelname)s | %(message)s',
                        handlers=[logging.StreamHandler(),logging.FileHandler(log_path,encoding='utf8')],force=True)
    log('PREPROCESS dataset=%s | protocol=%s | sample_limit=%s | log=%s',
        cfg['data']['dataset'],cfg['data'].get('split_protocol','official'),
        cfg['data']['max_samples_per_split'],log_path)
    records=prepare_dataset(cfg)
    log('Preprocessing COMPLETE: %s',{k:len(v) for k,v in records.items()})
    for split,rows in records.items():
        log('%s class counts: %s',split,dict(sorted(Counter(r['label'] for r in rows).items())))

if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('Usage: python scripts/prepare_data.py config/<dataset>.yaml')
    main(sys.argv[1])
