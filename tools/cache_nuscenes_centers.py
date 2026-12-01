"""Generate a resumable packed cache of the exact sampled depth-guided centers."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import islice
from pathlib import Path
from time import perf_counter

import cv2
from mmengine import Config, DictAction
import numpy as np

from dataset import OPENOCC_DATASET
from dataset.nuscenes_center_cache import CenterCache
from dataset.nuscenes_centers import InitNuScenesCenters
from dataset.nuscenes_depth import MetricDepthEstimator, sha256_file
from misc.nuscenes_study import configure_study, verify_study_inputs


def verified_images(frame, data):
    if len(frame['images']) != 6 or len(data['img_filename']) != 6:
        raise ValueError(f'Expected six camera images for {frame["sample_idx"]}')
    for record, filename in zip(frame['images'], data['img_filename']):
        if not Path(record['path']).samefile(filename):
            raise ValueError(f'Image path differs from the frozen frame: {filename}')
        payload = Path(filename).read_bytes()
        if hashlib.sha256(payload).hexdigest() != record['sha256']:
            raise ValueError(f'Image content differs from the frozen frame: {filename}')
        image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None or image.shape != (*record['shape'], 3) or image.dtype != np.uint8:
            raise ValueError(f'Invalid native nuScenes image: {filename}')
        yield image


def generate(cfg, args):
    study = cfg.study
    splits = tuple(split for split in ('train', 'val') if study[f'{split}_manifest'])
    selected = (args.split,) if args.split else splits
    if not selected or not set(selected) <= set(splits):
        raise ValueError('Set a frozen manifest for every requested split')
    verify_study_inputs(cfg, selected, require_cache=False)
    if study.center_init not in ('pseudo_lidar', 'hybrid'):
        raise ValueError('Packed depth-guided centers require pseudo_lidar or hybrid initialization')
    output = Path(study.center_cache)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifests = {split: sha256_file(study[f'{split}_manifest']) for split in splits}
    estimator = MetricDepthEstimator(args.depth_source, args.depth_checkpoint, args.device)
    initializer = InitNuScenesCenters(mode=study.center_init, num_anchor=study.num_anchor,
                                      seed=args.seed)
    cache = CenterCache(output, initializer.mode, initializer.count, args.seed,
                        initializer.pc_range, manifests)
    start = perf_counter()
    generated = 0
    reused = 0

    def missing_frames():
        nonlocal reused
        for split in selected:
            data = OPENOCC_DATASET.build(cfg[f'{split}_dataset_config'])
            for index, frame in enumerate(data.frozen_frames):
                try:
                    cache.read(frame['sample_idx'])
                except KeyError:
                    yield frame, data.get_frame_info(index)
                else:
                    reused += 1

    def commit(centers):
        nonlocal generated
        stats = {key: centers['center_stats'][key]
                 for key in ('candidate_count', 'unique_fraction', 'fallback')}
        cache.write(centers['sample_idx'], centers['anchor_points'], stats)
        generated += 1
        if generated % 50 == 0:
            print(f'{generated} packed frames generated', flush=True)

    try:
        frames = islice(missing_frames(), args.max_new_frames)
        if args.center_workers:
            pending = deque()
            with ThreadPoolExecutor(max_workers=args.center_workers) as pool:
                for frame, metadata in frames:
                    # Only the calling thread runs the depth model. Workers perform
                    # the same CPU projection and sampling on its native outputs.
                    depths = [estimator.predict(image) for image in verified_images(frame, metadata)]
                    pending.append(pool.submit(initializer.apply, metadata, None, depths))
                    if len(pending) > args.center_workers:
                        commit(pending.popleft().result())
                for future in pending:
                    commit(future.result())
        else:
            for frame, metadata in frames:
                depths = (estimator.predict(image) for image in verified_images(frame, metadata))
                commit(initializer.apply(metadata, None, depths=depths))
    finally:
        cache.close()
        print(f'{generated} frames generated, {reused} reused in {perf_counter() - start:.2f} seconds',
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--py-config', default='config/nuscenes_gaussianformer_study.py')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    parser.add_argument('--depth-source', required=True)
    parser.add_argument('--depth-checkpoint', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--split', choices=('train', 'val'))
    parser.add_argument('--max-new-frames', type=int)
    parser.add_argument('--center-workers', type=int, default=0,
                        help='Overlap CPU back-projection and sampling with GPU depth inference')
    args = parser.parse_args()
    cfg = Config.fromfile(args.py_config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    if not cfg.study.get('center_cache'):
        parser.error('Set study.center_cache to the packed database path')
    if args.max_new_frames is not None and args.max_new_frames < 1:
        parser.error('--max-new-frames must be positive')
    if args.center_workers < 0:
        parser.error('--center-workers must be nonnegative')
    configure_study(cfg, args.seed)
    generate(cfg, args)


if __name__ == '__main__':
    main()
