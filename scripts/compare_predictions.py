"""Compare locked prediction CSVs using one YAML declaration."""
from __future__ import annotations
from pathlib import Path
import sys
import yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from bmrga.utils.config import path_of
from bmrga.experiments.significance import compare_predictions,write_comparison


def main(config_path):
    cfg=yaml.safe_load(path_of(str(config_path)).read_text(encoding='utf8'))
    settings=cfg['prediction_comparison']
    fields={'left','right','output_dir','group_map','group_column','iterations','rng_seed','independent_groups'}
    if not isinstance(settings,dict) or set(settings)!=fields:
        raise ValueError('prediction_comparison must declare '+', '.join(sorted(fields)))
    destination=path_of(settings['output_dir'])
    if destination.exists():raise FileExistsError('Comparison output already exists; select a fresh YAML output_dir')
    report=compare_predictions([path_of(value) for value in settings['left']],
        [path_of(value) for value in settings['right']],
        group_map=path_of(settings['group_map']) if settings['group_map'] is not None else None,
        group_column=settings['group_column'],iterations=settings['iterations'],
        rng_seed=settings['rng_seed'],independent_groups=settings['independent_groups'])
    write_comparison(report,destination)
    print(f'Wrote paired comparison: {destination} | {report["samples"]} pairs / {report["groups"]} groups',flush=True)
    return report


if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('Usage: python scripts/compare_predictions.py config/<dataset>.yaml')
    main(sys.argv[1])
