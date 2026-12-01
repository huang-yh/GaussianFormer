"""Geometry in the keyframe LIDAR_TOP coordinates of SurroundOcc."""
import hashlib

import numpy as np


GRID_ORIGIN = (-50.0, -50.0, -5.0)
GRID_SHAPE = (200, 200, 16)
VOXEL_SIZE = 0.5
POINT_RANGE = (*GRID_ORIGIN, 50.0, 50.0, 3.0)


def backproject_depth(depth, lidar_to_image, pc_range=POINT_RANGE):
    """Convert native optical-axis depth through the loader's homogeneous projection."""
    v, u = np.nonzero(np.isfinite(depth) & (depth > 0))
    z = depth[v, u]
    inverse = np.linalg.inv(lidar_to_image)
    xyz = (u * z)[:, None] * inverse[:3, 0]
    xyz += (v * z)[:, None] * inverse[:3, 1]
    xyz += z[:, None] * inverse[:3, 2]
    xyz += inverse[:3, 3]
    return xyz[in_range(xyz, pc_range)].astype(np.float32)


def in_range(points, pc_range):
    bounds = np.asarray(pc_range)
    return (np.isfinite(points).all(axis=1) & (points >= bounds[:3]).all(axis=1)
            & (points < bounds[3:]).all(axis=1))


def project(points, lidar_to_image):
    projected = points @ lidar_to_image[:3, :3].T + lidar_to_image[:3, 3]
    z = projected[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = projected[:, :2] / z[:, None]
    return uv, z


def in_frustum(points, projections, image_wh):
    visible = np.zeros(len(points), dtype=bool)
    for projection, (width, height) in zip(projections, image_wh):
        uv, z = project(points, projection)
        visible |= ((z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < width)
                    & (uv[:, 1] >= 0) & (uv[:, 1] < height))
    return visible


def load_lidar_xyz(path):
    with open(path, 'rb') as stream:
        payload = stream.read()
    if len(payload) % 20:
        raise ValueError(f'Expected five float32 values per nuScenes return: {path}')
    return np.frombuffer(payload, dtype='<f4').reshape(-1, 5)[:, :3].copy()


def sample_anchor_points(candidates, count, seed, frame_key, pc_range=POINT_RANGE):
    if count <= 0 or not frame_key:
        raise ValueError('Point sampling requires a positive count and frame key')
    candidates = candidates[in_range(candidates, pc_range)]
    bounds = np.asarray(pc_range)
    key = hashlib.sha256(f'{seed}:{frame_key}'.encode()).digest()
    rng = np.random.default_rng(int.from_bytes(key[:8], 'little'))
    num_candidates = len(candidates)
    if num_candidates:
        ordering = rng.permutation(num_candidates)
        selected = candidates[np.resize(ordering, count)]
        normalized = ((selected - bounds[:3]) / (bounds[3:] - bounds[:3])).astype(np.float32)
    else:
        normalized = rng.random((count, 3), dtype=np.float32)
    stats = dict(candidate_count=num_candidates,
                 unique_fraction=len(np.unique(normalized, axis=0)) / count,
                 fallback=num_candidates == 0)
    return normalized, stats
