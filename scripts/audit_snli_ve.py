"""Audit every SNLI-VE Parquet metadata row without expanding image bytes."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from bmrga.data.snli_audit import audit_parquet, write_audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--output', required=True, type=Path, help='Fresh report directory')
    parser.add_argument('--batch-size', type=int, default=4096)
    parser.add_argument('--image-samples-per-split', type=int, default=3,
                        help='Decode first row from evenly spaced shards; 0 disables sampled image reads')
    parser.add_argument('--hash-files', action='store_true', help='Also stream full source bytes for SHA256 identity')
    parser.add_argument('--verify-all-images', action='store_true',
                        help='Hash every image occurrence and decode each unique filename/byte identity; no extraction')
    parser.add_argument('--processed-jpeg-quality', type=int, default=92,
                        help='JPEG normalization quality for exact processed-image leakage checks (default: 92)')
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('Output already exists; select a fresh report directory')
    def status(split, shard):
        print(f'Audit metadata {split}: {shard}', flush=True)
    try:
        report = audit_parquet(args.directory, batch_size=args.batch_size,
            image_samples_per_split=args.image_samples_per_split,
            hash_files=args.hash_files, verify_all_images=args.verify_all_images,
            processed_jpeg_quality=args.processed_jpeg_quality, progress=status)
        output = write_audit(report, args.output)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(f'Complete: {report["total_rows"]} rows / {report["total_shards"]} shards; {output}')
    for split, summary in report['splits'].items():
        print(f'{split}: classes={summary["class_counts"]}, unique_images={summary["unique_image_filenames"]}, '
              f'duplicate_pairs={summary["duplicate_pair_groups"]}, conflicts={summary["conflicting_pair_groups"]}')
    full = report['full_image_verification']
    print(f'Image filenames disjoint: {report["image_filename_disjoint"]}; '
          f'full image verification: {full.get("passed", "not performed")}')
    if full.get('issues'):
        print(f'Image issues: {full["issues"]}')
    return int(not report['image_filename_disjoint'] or (args.verify_all_images and not full['passed']))


if __name__ == '__main__':
    raise SystemExit(main())
