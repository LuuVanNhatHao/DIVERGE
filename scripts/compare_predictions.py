"""Compare two validation-locked model runs using paired prediction CSVs."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from bmrga.experiments.significance import compare_predictions, write_comparison


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--left', nargs='+', required=True, type=Path, help='Prediction CSV(s) for one model/checkpoint/seed')
    parser.add_argument('--right', nargs='+', required=True, type=Path, help='Paired CSV(s) for the other model, same training seed')
    parser.add_argument('--output', required=True, type=Path, help='Fresh destination directory')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--group-map', type=Path, help='CSV with split,id,group; repeated articles/images share one group')
    group.add_argument('--group-column', help='Identical explicit group column in both prediction exports')
    parser.add_argument('--iterations', type=int, default=2000, help='Paired group bootstrap draws, 100-100000 (default: 2000)')
    parser.add_argument('--rng-seed', type=int, default=2026)
    parser.add_argument('--independent-groups', action='store_true',
                        help='Declare independent singleton groups across splits for exact McNemar; repeated groups remain ineligible')
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('Output directory already exists; choose a fresh --output')
    try:
        report = compare_predictions(args.left, args.right, group_map=args.group_map,
            group_column=args.group_column, iterations=args.iterations, rng_seed=args.rng_seed,
            independent_groups=args.independent_groups)
        destination = write_comparison(report, args.output)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f'Wrote paired comparison: {destination} | {report["samples"]} pairs / {report["groups"]} groups')
    for row in report['metrics']:
        print(f'{row["metric"]}: delta(left-right)={row["delta_left_minus_right"]:.6f}; '
              f'95% CI [{row["ci95_lower"]:.6f}, {row["ci95_upper"]:.6f}]')
    print(f'Exact McNemar p: {report["mcnemar"]["pvalue"] if report["mcnemar"]["available"] else "N/A"}; {report["mcnemar"]["reason"]}')
    return report


if __name__ == '__main__':
    main()
