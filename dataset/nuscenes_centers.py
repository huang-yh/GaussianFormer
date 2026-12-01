"""Optional point initialization before the baseline image augmentation."""
import time

import numpy as np

from . import OPENOCC_TRANSFORMS
from .nuscenes_center_cache import CenterCache
from .nuscenes_depth import cache_entry, load_cached_depth
from .nuscenes_geometry import (POINT_RANGE, backproject_depth, in_frustum, in_range,
                                load_lidar_xyz, sample_anchor_points)


@OPENOCC_TRANSFORMS.register_module()
class InitNuScenesCenters:
    def __init__(self, mode='learned', num_anchor=12800, seed=42, cache_root=None,
                 pc_range=POINT_RANGE, center_cache=None):
        if mode not in ('learned', 'pseudo_lidar', 'hybrid', 'lidar'):
            raise ValueError(f'Unsupported center initialization: {mode}')
        if mode == 'hybrid' and num_anchor % 2:
            raise ValueError('Hybrid requires an even Gaussian count')
        self.mode = mode
        self.count = num_anchor // 2 if mode == 'hybrid' else num_anchor
        self.pc_range = pc_range
        self.seed = seed
        self.cache_root = cache_root
        self.center_cache = (CenterCache(center_cache, mode, self.count, seed, pc_range)
                             if center_cache and mode in ('pseudo_lidar', 'hybrid') else None)

    def read_depths(self, results, images):
        if not self.cache_root:
            raise ValueError('Pseudo-LiDAR and hybrid require a depth cache root')
        for path, image in zip(results['img_filename'], images):
            entry, metadata = cache_entry(self.cache_root, results['sample_idx'], path, image.shape[:2])
            yield load_cached_depth(entry, metadata, image.shape[:2])

    def apply(self, results, images, depths=None, scan=None):
        """Use already decoded inputs for a profile, or read the study inputs for training."""
        start = time.perf_counter()
        if self.center_cache is not None and depths is None:
            results['anchor_points'], stats = self.center_cache.read(results['sample_idx'])
            elapsed = time.perf_counter() - start
            results['center_stats'] = dict(stats, cache_seconds=elapsed, center_seconds=elapsed)
            return results
        cache_seconds = 0.
        if self.mode in ('pseudo_lidar', 'hybrid'):
            read_cache = depths is None
            depths = iter(self.read_depths(results, images) if read_cache else depths)
            views = []
            for projection in results['lidar2img']:
                read_start = time.perf_counter()
                depth = next(depths)
                if read_cache:
                    cache_seconds += time.perf_counter() - read_start
                views.append(backproject_depth(depth, projection, self.pc_range))
            candidates = np.concatenate(views)
        elif self.mode == 'lidar':
            if scan is None:
                scan = load_lidar_xyz(results['pts_filename'])
            scan = scan[in_range(scan, self.pc_range)]
            candidates = scan[in_frustum(scan, results['lidar2img'],
                                         [(im.shape[1], im.shape[0]) for im in images])]
        else:
            candidates = None

        if candidates is None:
            stats = {}
        else:
            results['anchor_points'], stats = sample_anchor_points(
                candidates, self.count, self.seed, results['sample_idx'], self.pc_range)
        results['center_stats'] = dict(stats, cache_seconds=cache_seconds,
                                       center_seconds=time.perf_counter() - start)
        return results

    def __call__(self, results):
        return self.apply(results, results['img'])
