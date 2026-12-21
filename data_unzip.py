"""Acquire the configured MiRAGeNews and MM-Health bundle."""
import argparse

from tools.diverge import main


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('yaml_file', nargs='?', default='config/download.yaml')
    args = parser.parse_args()
    raise SystemExit(main([args.yaml_file, 'acquire-data']))
