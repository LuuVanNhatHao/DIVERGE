"""Usage: python scripts/run.py config/mirage_news.yaml"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from bmrga.utils.config import read_config
from bmrga.engine.workflow import run


def main(config_path):
    return run(read_config(config_path))


if __name__=='__main__':
    if len(sys.argv)!=2:
        raise SystemExit('Usage: python scripts/run.py config/<dataset>.yaml')
    main(sys.argv[1])
