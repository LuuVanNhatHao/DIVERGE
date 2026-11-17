"""Usage: python scripts/train.py config/mirage_news.yaml"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from bmrga.utils.config import read_config
from bmrga.engine.runner import train


def main(config_path:str):
    """One YAML argument; all training behavior remains in the engine."""
    return train(read_config(config_path))


if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('Usage: python scripts/train.py config/<dataset>.yaml')
    main(sys.argv[1])
