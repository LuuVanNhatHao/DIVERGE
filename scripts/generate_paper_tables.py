"""Usage: python scripts/generate_paper_tables.py config/<dataset>.yaml"""
from __future__ import annotations
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from bmrga.utils.config import read_config
from bmrga.reporting import load_evidence
from bmrga.reporting.export import export_paper_tables


def main(config_path):
    cfg=read_config(config_path)
    if 'diverge' in cfg.get('experiments',{}):
        from bmrga.reporting.diverge import export_tables
        return export_tables(cfg)
    if 'roadmap' in cfg.get('experiments',{}):
        from bmrga.reporting.discriminative import export_discriminative_tables
        return export_discriminative_tables(cfg)
    if 'paper_reporting' not in cfg:raise ValueError('The YAML must declare paper_reporting')
    print('Load and verify normalized experiment evidence; no models or datasets are trained',flush=True)
    bundle=load_evidence(cfg,strict=True)
    return export_paper_tables(bundle,cfg['paper_reporting'])


if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('Usage: python scripts/generate_paper_tables.py config/<dataset>.yaml')
    main(sys.argv[1])
