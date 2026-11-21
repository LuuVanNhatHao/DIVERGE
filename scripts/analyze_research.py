"""Usage: python scripts/analyze_research.py config/mirage_news.yaml"""
from __future__ import annotations
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from bmrga.experiments.research_analysis import analyze_research


def main(config_path):
    return analyze_research(config_path)


if __name__=='__main__':
    if len(sys.argv)!=2:
        raise SystemExit('Usage: python scripts/analyze_research.py config/<dataset>.yaml')
    main(sys.argv[1])
