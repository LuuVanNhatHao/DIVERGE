"""DIVERGE v1 scoped cohort: an explicit action and one YAML are required."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'tools')]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'preflight', 'execute', 'summarize', 'smoke'))
    parser.add_argument('configuration')
    args = parser.parse_args(argv)
    from diverge_core.controller import dispatch
    return dispatch(args.action, args.configuration)


if __name__ == '__main__':
    result = main()
    raise SystemExit(2 if result.get('status') == 'BLOCKED' else 0)
