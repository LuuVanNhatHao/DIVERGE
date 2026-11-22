"""Usage: python scripts/evaluate_interventions.py config/<dataset>.yaml"""
from __future__ import annotations
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main(config_path):
    from bmrga.experiments.benchmark import run_research_family
    return run_research_family(config_path,'interventions')


if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('Usage: python scripts/evaluate_interventions.py config/<dataset>.yaml')
    main(sys.argv[1])
