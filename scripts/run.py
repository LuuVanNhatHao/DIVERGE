"""Usage: python scripts/run.py config/mirage_news.yaml"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from bmrga.utils.config import read_config
from bmrga.engine.workflow import run


def main(config_path):
    cfg=read_config(config_path)
    if cfg.get('experiments',{}).get('enabled',False):
        from bmrga.experiments.benchmark import run_benchmark
        return run_benchmark(config_path)
    return run(cfg)


if __name__=='__main__':
    if len(sys.argv)!=2:
        raise SystemExit('Usage: python scripts/run.py config/<dataset>.yaml')
    main(sys.argv[1])
