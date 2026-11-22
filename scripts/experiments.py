"""Plan, execute and summarize concrete paired-seed BMRGA experiments."""
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from bmrga.experiments.controller import run_experiment_config


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if len(arguments) == 1 and Path(arguments[0]).suffix.lower() in ('.yaml', '.yml'):
        import yaml
        from bmrga.utils.config import path_of
        source=yaml.safe_load(path_of(arguments[0]).read_text(encoding='utf8'))
        if isinstance(source,dict) and source.get('experiments',{}).get('enabled',False):
            from bmrga.experiments.benchmark import run_benchmark
            run_benchmark(arguments[0])
            return 0
        report = run_experiment_config(arguments[0])
        complete = sum(row['status'] == 'complete' for row in report['runs'])
        print(f'Active experiment results: {complete}/{len(report["runs"])} complete', flush=True)
        return 0
    raise SystemExit('Usage: python scripts/experiments.py config/<dataset-or-controller>.yaml')


if __name__ == '__main__':
    raise SystemExit(main())
