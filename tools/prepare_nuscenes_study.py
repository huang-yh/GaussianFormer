"""Validate released GaussianFormer infos and freeze the study frame manifests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from dataset import NuScenesDataset
from dataset.nuscenes_depth import sha256_file
from dataset.nuscenes_geometry import GRID_SHAPE, load_lidar_xyz
from misc.nuscenes_study import write_json


def validate_sparse_labels(path):
    labels = np.load(path, allow_pickle=False)
    if labels.ndim != 2 or labels.shape[1] != 4 or labels.dtype.kind not in 'iu':
        raise ValueError(f'Expected an integer [N,4] SurroundOcc array: {path}')
    if ((labels < 0) | (labels >= (*GRID_SHAPE, 18))).any():
        raise ValueError(f'Invalid SurroundOcc voxel coordinate or label: {path}')
    return labels


def official_lidar_keyframes(metadata_dir):
    metadata_dir = Path(metadata_dir)
    with (metadata_dir / 'sample_data.json').open() as stream:
        data = json.load(stream)
    return {row['filename']: (row['sample_token'], row['token']) for row in data
            if row['is_key_frame'] and Path(row['filename']).parent.name == 'LIDAR_TOP'}


def describe_frame(dataset, data_root, occ_root, lidar_map, index):
    meta = dataset.get_frame_info(index)
    lidar = Path(meta['pts_filename']).resolve()
    sample = meta['sample_idx'] or lidar.name
    label = occ_root / (lidar.name + '.npy')
    validate_sparse_labels(label)
    if lidar_map is not None:
        relative_lidar = lidar.relative_to(data_root).as_posix()
        tokens = lidar_map.get(relative_lidar)
        if tokens is None or sample not in (*tokens, lidar.name):
            raise ValueError(f'LIDAR_TOP is not the official matched keyframe: {lidar}, {sample}')
        load_lidar_xyz(lidar)
    images = []
    for camera, image_path, projection in zip(dataset.sensor_types, meta['img_filename'],
                                              meta['lidar2img']):
        path = Path(image_path).resolve()
        # Decode and hash the same bytes with a single filesystem read.
        encoded = path.read_bytes()
        image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8),
                             cv2.IMREAD_UNCHANGED) if encoded else None
        if image is None or image.shape != (900, 1600, 3):
            raise ValueError(f'Expected native image shape [900,1600,3]: {path}')
        if not np.isfinite(projection).all() or abs(np.linalg.det(projection)) < 1e-10:
            raise ValueError(f'Invalid projection for {path}')
        images.append(dict(camera=camera, path=str(path), shape=list(image.shape[:2]),
                           sha256=hashlib.sha256(encoded).hexdigest()))
    if len({image['path'] for image in images}) != 6:
        raise ValueError(f'Expected six unique camera files for {sample}')
    return dict(source_index=index, scene_token=meta['scene_token'],
                sample_idx=sample, timestamp=meta['timestamp'], images=images,
                lidar_path=str(lidar), label_path=str(label))


def build_manifest(infos, data_root, occ_root, split, limit=None, lidar_map=None, workers=1):
    dataset = NuScenesDataset(data_root=str(data_root), imageset=str(infos),
                              pipeline=[], phase=split)
    size = len(dataset)
    if not size or (limit is not None and not 0 < limit <= size):
        raise ValueError('Manifest limit must be between one and the dataset size')
    if workers < 1:
        raise ValueError('Manifest validation requires at least one worker')
    source_indices = (range(size) if limit is None else
                      np.linspace(0, size - 1, limit, dtype=int).tolist())
    if len(set(map(tuple, dataset.keyframes))) != size:
        raise ValueError(f'Duplicate frame indices in the {split} infos')
    data_root = Path(data_root).resolve()
    occ_root = Path(occ_root).resolve()
    frame_at = partial(describe_frame, dataset, data_root, occ_root, lidar_map)
    frames = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(source_indices), 256):
            frames.extend(pool.map(frame_at, source_indices[start:start + 256]))
            if len(frames) % 2048 == 0 or len(frames) == len(source_indices):
                print(f'{split}: validated {len(frames)} / {len(source_indices)} frames', flush=True)
    for field in ('sample_idx', 'lidar_path', 'label_path'):
        if len({row[field] for row in frames}) != len(frames):
            raise ValueError(f'Duplicate {field} in the {split} manifest')
    return dict(split=split, infos_path=str(Path(infos).resolve()), infos_sha256=sha256_file(infos),
                data_root=str(data_root), occ_root=str(occ_root),
                lidar_verified=lidar_map is not None, source_size=size, frames=frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--occ-root', required=True)
    parser.add_argument('--train-infos', required=True)
    parser.add_argument('--val-infos', required=True)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--train-limit', type=int)
    parser.add_argument('--val-limit', type=int)
    parser.add_argument('--lidar-metadata', help='Official nuScenes v1.0-trainval JSON directory')
    parser.add_argument('--workers', type=int, default=1,
                        help='Number of frame validation threads')
    args = parser.parse_args()
    lidar_map = official_lidar_keyframes(args.lidar_metadata) if args.lidar_metadata else None
    train = build_manifest(args.train_infos, args.data_root, args.occ_root, 'train',
                           args.train_limit, lidar_map, args.workers)
    val = build_manifest(args.val_infos, args.data_root, args.occ_root, 'val',
                         args.val_limit, lidar_map, args.workers)
    for field in ('scene_token', 'sample_idx', 'lidar_path', 'label_path'):
        if {row[field] for row in train['frames']} & {row[field] for row in val['frames']}:
            raise ValueError(f'Train and validation overlap by {field}')
    train_images = {image['path'] for frame in train['frames'] for image in frame['images']}
    val_images = {image['path'] for frame in val['frames'] for image in frame['images']}
    if train_images & val_images:
        raise ValueError('Train and validation camera files overlap')
    for manifest in (train, val):
        path = args.output_dir / (manifest['split'] + '.json')
        write_json(path, manifest)
        print(f"{path}: {len(manifest['frames'])} / {manifest['source_size']} frames, {sha256_file(path)}")


if __name__ == '__main__':
    main()
