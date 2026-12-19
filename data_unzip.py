"""Download/extract the raw bundle; optional dataset YAML retains preparation alias.

Usage: python data_unzip.py [config/<download-or-dataset>.yaml]
The zero-argument command reads config/data_download_external_memes.yaml.
The original Mirage/Health bundle remains available with config/data_download.yaml.
Importing this module never downloads or extracts data.
"""
from __future__ import annotations

import sys
from pathlib import Path


def main(config_path=None):
    from runpy import run_path
    import yaml
    root=Path(__file__).resolve().parent
    selected=Path(config_path) if config_path is not None else root/'config'/'data_download_external_memes.yaml'
    if not selected.is_absolute():selected=root/selected
    cfg=yaml.safe_load(selected.read_text(encoding='utf8'))
    if not isinstance(cfg,dict):raise ValueError('Data configuration must be a YAML mapping')
    if 'external_meme_bundle' in cfg:
        sys.path.insert(0,str(root/'src'))
        from diverge_meme.acquisition import acquire
        return acquire(cfg['external_meme_bundle'],root)
    if 'download' in cfg:
        sys.path.insert(0,str(root/'src'))
        from bmrga.data.acquisition import acquire_bundle
        return acquire_bundle(cfg)
    print('data_unzip.py delegates to scripts/prepare_data.py with the same YAML',flush=True)
    namespace=run_path(str(root/'scripts'/'prepare_data.py'))
    return namespace['main'](str(config_path))


if __name__=='__main__':
    if len(sys.argv)>2:
        raise SystemExit('Usage: python data_unzip.py [config/<download-or-dataset>.yaml]')
    main(sys.argv[1] if len(sys.argv)==2 else None)
