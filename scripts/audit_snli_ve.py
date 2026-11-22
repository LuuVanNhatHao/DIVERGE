"""Audit SNLI-VE with one YAML declaration; never extract images implicitly."""
from __future__ import annotations
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from bmrga.utils.config import read_config,path_of
from bmrga.data.snli_audit import audit_parquet,write_audit


def main(config_path):
    cfg=read_config(str(config_path));settings=cfg['audit']
    fields={'output_dir','batch_size','image_samples_per_split','hash_files','verify_all_images','processed_jpeg_quality'}
    if cfg['data']['dataset']!='snli_ve' or not isinstance(settings,dict) or set(settings)!=fields:
        raise ValueError('SNLI-VE audit requires its dataset and explicit YAML audit settings')
    destination=path_of(settings['output_dir'])
    if destination.exists():raise FileExistsError('Audit output exists; select a fresh YAML output_dir')
    def status(split,shard):print(f'Audit metadata {split}: {shard}',flush=True)
    report=audit_parquet(path_of(cfg['data']['parquet_dir']),progress=status,
        **{key:settings[key] for key in fields-{'output_dir'}})
    write_audit(report,destination)
    print(f'Complete: {report["total_rows"]} rows / {report["total_shards"]} shards; {destination}',flush=True)
    full=report['full_image_verification']
    return int(not report['image_filename_disjoint'] or (settings['verify_all_images'] and not full['passed']))


if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('Usage: python scripts/audit_snli_ve.py config/snli_ve.yaml')
    raise SystemExit(main(sys.argv[1]))
