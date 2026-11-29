"""Usage: python scripts/analyze_research.py config/mirage_news.yaml"""
from __future__ import annotations
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from bmrga.experiments.research_analysis import analyze_research


def main(config_path):
    from bmrga.utils.config import read_config
    cfg=read_config(config_path)
    if 'roadmap' in cfg.get('experiments',{}):
        from bmrga.reporting.discriminative import export_discriminative_tables
        return export_discriminative_tables(cfg)
    return analyze_research(config_path)


if __name__=='__main__':
    if len(sys.argv)!=2:
        raise SystemExit('Usage: python scripts/analyze_research.py config/<dataset>.yaml')
    main(sys.argv[1])
