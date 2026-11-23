"""Compatibility alias for explicit YAML-controlled dataset preparation.

Usage: python data_unzip.py config/<dataset>.yaml
Raw datasets must already be supplied at the configured locations. Importing
this module never downloads data or extracts an arbitrary archive into cwd.
"""
from __future__ import annotations

import sys
from pathlib import Path


def main(config_path):
    from runpy import run_path
    print('data_unzip.py delegates to scripts/prepare_data.py with the same YAML',flush=True)
    namespace=run_path(str(Path(__file__).resolve().parent/'scripts'/'prepare_data.py'))
    return namespace['main'](config_path)


if __name__=='__main__':
    if len(sys.argv)!=2:
        raise SystemExit('Usage: python data_unzip.py config/<dataset>.yaml')
    main(sys.argv[1])
