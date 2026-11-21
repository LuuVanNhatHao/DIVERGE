"""Plan, execute and summarize concrete paired-seed BMRGA experiments."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from bmrga.experiments import create_plan, execute_plan, summarize_plan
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
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    plan = commands.add_parser('plan', help='Materialize validated independent training configs; no model downloads')
    plan.add_argument('config')
    plan.add_argument('--output', required=True, help='Fresh suite directory')
    plan.add_argument('--preset', choices=('main', 'mechanism', 'solver', 'sensitivity'), default='main')
    plan.add_argument('--seeds', nargs='+', type=int, default=[42, 123, 2026])
    plan.add_argument('--only', nargs='+', help='Select variant names, including full if a reference is needed')
    execute = commands.add_parser('execute', help='Run actual preparation/train/evaluation sequentially')
    execute.add_argument('directory')
    execute.add_argument('--only', nargs='+', help='Select concrete run IDs, e.g. full__seed_42')
    execute.add_argument('--continue-on-error', action='store_true')
    summary = commands.add_parser('summarize', help='Audit measured artifacts and write CSV/JSON/Markdown')
    summary.add_argument('directory')
    args = parser.parse_args(arguments)
    if args.command == 'plan':
        result = create_plan(args.config, args.output, preset=args.preset, seeds=args.seeds, only=args.only)
        print(f'Created {len(result["runs"])} independently trained runs in {Path(args.output).resolve()}')
    elif args.command == 'execute':
        result = execute_plan(args.directory, only=args.only, continue_on_error=args.continue_on_error)
        failed = [key for key, value in result['runs'].items() if value['status'] == 'failed']
        print(f'Execution ledger: {Path(args.directory).resolve()/"execution.json"}')
        return int(bool(failed))
    else:
        result = summarize_plan(args.directory)
        complete = sum(row['status'] == 'complete' for row in result['runs'])
        print(f'Measured runs: {complete}/{len(result["runs"])}; report: {Path(args.directory).resolve()/"report.md"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
