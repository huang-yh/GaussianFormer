"""Generate or preflight six-view metric depth for frozen frame manifests."""
import argparse
from pathlib import Path
import time

import cv2

from dataset.nuscenes_depth import (DEPTH_SETTINGS, MetricDepthEstimator, cache_entry,
                                    load_cached_depth, sha256_file, write_cached_depth)
from misc.nuscenes_study import read_manifest, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifests', nargs='+')
    parser.add_argument('--cache-root', required=True)
    parser.add_argument('--output', required=True, help='Cache manifest JSON')
    parser.add_argument('--depth-source')
    parser.add_argument('--depth-checkpoint')
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if not args.validate_only and (not args.depth_source or not args.depth_checkpoint):
        parser.error('cache generation requires --depth-source and --depth-checkpoint')
    estimator = None if args.validate_only else MetricDepthEstimator(
        args.depth_source, args.depth_checkpoint, args.device)
    start = time.perf_counter()
    entries = {}
    generated = 0
    for path in args.manifests:
        for frame_index, frame in enumerate(read_manifest(path)['frames']):
            for image in frame['images']:
                source = image['path']
                sha = sha256_file(source)
                if sha != image['sha256']:
                    raise ValueError(f'Source image differs from frozen manifest: {source}')
                entry, metadata = cache_entry(args.cache_root, frame['sample_idx'], source,
                                              image['shape'], sha)
                try:
                    load_cached_depth(entry, metadata, image['shape'])
                except (FileNotFoundError, ValueError):
                    if args.validate_only:
                        raise
                    depth = estimator.predict(cv2.imread(source))
                    write_cached_depth(entry, metadata, depth)
                    load_cached_depth(entry, metadata, image['shape'])
                    generated += 1
                key = sha + ':' + frame['sample_idx'] + ':' + source
                entries[key] = entry.name
            if frame_index % 50 == 0:
                print(f'{path}: {frame_index + 1} frames validated', flush=True)
    write_json(args.output, dict(cache_root=str(Path(args.cache_root).resolve()),
                                 settings=DEPTH_SETTINGS, entries=entries))
    print(f'{len(entries)} depth files validated, {generated} generated, '
          f'{time.perf_counter() - start:.2f} seconds')


if __name__ == '__main__':
    main()
