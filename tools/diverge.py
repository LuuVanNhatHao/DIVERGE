"""Run DIVERGE data preparation and registered studies from one command."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = {
    'acquire-data': ('data_unzip.py', 'Fetch and extract a configured dataset archive'),
    'prepare-data': ('scripts/prepare_data.py', 'Prepare image and text manifests'),
    'cache-encoders': ('tools/cache_pretrained.py', 'Populate the pinned encoder cache'),
    'mechanistic': ('tools/diverge_v25_vast.py', 'Run the paired V2.5 mechanistic study'),
    'pilot': ('tools/diverge_v3.py', 'Fit and evaluate the V3 correction policy'),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='workflow', required=True)
    for name, (entrypoint, description) in WORKFLOWS.items():
        command = commands.add_parser(name, help=description, description=description)
        command.add_argument('yaml_file', help='Configuration path relative to the repository or absolute')
        command.set_defaults(entrypoint=entrypoint)
    args = parser.parse_args(argv)
    command = [sys.executable, '-B', str(ROOT / args.entrypoint), args.yaml_file]
    return subprocess.run(command, cwd=ROOT).returncode


if __name__ == '__main__':
    raise SystemExit(main())
