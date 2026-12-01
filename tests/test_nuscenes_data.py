import pickle
import sqlite3

import cv2
from mmengine import Config
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from dataset import NuScenesDataset, OPENOCC_DATASET
from dataset.nuscenes_center_cache import CenterCache
from dataset.nuscenes_centers import InitNuScenesCenters
from dataset.nuscenes_depth import cache_entry, load_cached_depth, write_cached_depth
from dataset.sampler import StudyEpochSampler
from dataset.transform_3d import LoadOccupancySurroundOcc
from misc.nuscenes_study import (configure_study, read_manifest, save_study_checkpoint,
                                verify_study_inputs, write_json)
from tools.prepare_nuscenes_study import build_manifest, validate_sparse_labels


class AugmentedFrames(NuScenesDataset):
    def __init__(self):
        self.augmentation_seed = 42
        self.test_mode = False

    def __len__(self):
        return 11

    def _get_item(self, index):
        return index, np.random.randint(2**30)


@pytest.mark.parametrize('shuffle', [True, False])
def test_resumable_sampler_keeps_order_and_augmentations(shuffle):
    def load(start, workers):
        frames = AugmentedFrames()
        sampler = StudyEpochSampler(frames, seed=42, shuffle=shuffle)
        sampler.set_epoch(3, start)
        loader = DataLoader(frames, sampler=sampler, num_workers=workers, batch_size=None,
                            generator=torch.Generator().manual_seed(7))
        return [tuple(row) for row in loader]

    whole = load(0, 2)
    assert sorted(idx for idx, _ in whole) == list(range(11))
    assert load(5, 1) == whole[5:]
    assert load(5, 0) == whole[5:]
    assert load(11, 0) == []


def test_study_checkpoint_keeps_previous_resume_target_on_write_failure(tmp_path, monkeypatch):
    save_study_checkpoint(tmp_path, 'iter.pth', dict(global_iter=2))
    latest = tmp_path / 'latest.pth'
    assert latest.resolve() == tmp_path / 'iter.pth'
    assert torch.load(latest)['global_iter'] == 2

    def interrupted_write(state, path):
        path.write_bytes(b'partial checkpoint')
        raise OSError('interrupted')

    with monkeypatch.context() as patch:
        patch.setattr(torch, 'save', interrupted_write)
        with pytest.raises(OSError, match='interrupted'):
            save_study_checkpoint(tmp_path, 'iter.pth', dict(global_iter=3))
    assert torch.load(latest)['global_iter'] == 2
    save_study_checkpoint(tmp_path, 'epoch_1.pth', dict(global_iter=4), ['a', 'b', 'c', 'd'])
    assert latest.resolve() == tmp_path / 'epoch_1.pth'
    assert torch.load(latest)['global_iter'] == 4
    assert read_manifest(tmp_path / 'epoch_1_sample_order.json') == ['a', 'b', 'c', 'd']
    assert len(read_manifest(tmp_path / 'epoch_1.pth.json')['sha256']) == 64


def test_sparse_taxonomy_grid_and_unknown_mask(tmp_path):
    path = tmp_path / 'frame.bin.npy'
    labels = np.array([[1, 10, 2, 16], [3, 0, 7, 0], [10, 1, 2, 2]], dtype=np.int64)
    np.save(path, labels)
    np.testing.assert_array_equal(validate_sparse_labels(path), labels)
    output = LoadOccupancySurroundOcc(tmp_path, semantic=True)(dict(pts_filename='frame.bin'))
    volume = output['occ_label']
    assert volume.shape == (200, 200, 16)
    assert [volume[1, 10, 2], volume[10, 1, 2], volume[10, 1, 3]] == [16, 2, 17]
    assert not output['occ_cam_mask'][3, 0, 7]
    np.testing.assert_array_equal(output['occ_xyz'][1, 10, 2], [-49.25, -44.75, -3.75])
    np.save(path, np.array([[1, 10, 2, 18]]))
    with pytest.raises(ValueError, match='Invalid'):
        validate_sparse_labels(path)


def test_depth_cache_missing_corrupt_and_image_identity(tmp_path):
    image = tmp_path / 'sample.jpg'
    image.write_bytes(b'native image identity')
    depth = np.array([[2., np.nan], [0., 7.]], dtype=np.float32)
    cache, metadata = cache_entry(tmp_path, 'frame', image, depth.shape)
    with pytest.raises(FileNotFoundError, match='Missing depth'):
        load_cached_depth(cache, metadata, depth.shape)
    write_cached_depth(cache, metadata, depth)
    np.testing.assert_array_equal(load_cached_depth(cache, metadata, depth.shape), depth)
    with pytest.raises(ValueError, match='metadata mismatch'):
        load_cached_depth(cache, '{}', depth.shape)
    np.savez(cache, metadata=metadata, depth=depth.astype(np.float64))
    with pytest.raises(ValueError, match='float32'):
        load_cached_depth(cache, metadata, depth.shape)
    cache.write_bytes(b'broken')
    with pytest.raises(ValueError, match='Corrupt'):
        load_cached_depth(cache, metadata, depth.shape)
    image.write_bytes(b'changed pixels')
    assert cache_entry(tmp_path, 'frame', image, depth.shape)[0] != cache


def test_cached_and_fresh_center_transform_equivalence(tmp_path):
    shape = (2, 2)
    images = [np.zeros((*shape, 3), np.uint8) for _ in range(6)]
    depths = [np.full(shape, i / 4 + 1, np.float32) for i in range(6)]
    paths = []
    for i, depth in enumerate(depths):
        filename = tmp_path / f'camera{i}.jpg'
        filename.write_bytes(f'image-{i}'.encode())
        paths.append(filename)
        entry, metadata = cache_entry(tmp_path, 't0', filename, shape)
        write_cached_depth(entry, metadata, depth)
    meta = dict(sample_idx='t0', img_filename=paths,
                lidar2img=np.repeat(np.eye(4)[None], 6, axis=0))
    initializer = InitNuScenesCenters(mode='hybrid', num_anchor=12800, cache_root=tmp_path)
    online = initializer.apply(dict(meta), images, depths=depths)
    cached = initializer.apply(dict(meta), images)
    np.testing.assert_array_equal(online['anchor_points'], cached['anchor_points'])
    assert cached['center_stats']['candidate_count'] == 24
    assert online['center_stats']['cache_seconds'] == 0
    empty = initializer.apply(dict(meta), images, depths=[np.zeros_like(d) for d in depths])
    assert empty['center_stats']['fallback']
    assert empty['anchor_points'].shape == (6400, 3)

    packed_path = tmp_path / 'centers.sqlite'
    args = ('hybrid', 6400, 42, initializer.pc_range)
    cache = CenterCache(packed_path, *args, manifests={'val': 'frozen-hash'})
    stats = {key: online['center_stats'][key] for key in ('candidate_count', 'unique_fraction', 'fallback')}
    cache.write('t0', online['anchor_points'], stats)
    cache.close()
    packed_initializer = InitNuScenesCenters(mode='hybrid', num_anchor=12800, center_cache=packed_path)
    packed = packed_initializer.apply(dict(meta), images)
    np.testing.assert_array_equal(packed['anchor_points'], online['anchor_points'])
    assert {key: packed['center_stats'][key] for key in stats} == stats
    packed_initializer.center_cache.close()
    reader = CenterCache(packed_path, *args)
    try:
        reader.validate_split('val', 'frozen-hash', [meta])
        with pytest.raises(ValueError, match='cache settings'):
            CenterCache(packed_path, 'hybrid', 6400, 43, initializer.pc_range).read('t0')
        with pytest.raises(ValueError, match='frozen val manifest'):
            reader.validate_split('val', 'changed-hash', [meta])
        with pytest.raises(KeyError, match='Missing packed centers'):
            reader.read('absent')
        with sqlite3.connect(packed_path) as conn:
            conn.execute('UPDATE centers SET xyz = ? WHERE frame = ?', (b'bad', 't0'))
        with pytest.raises(ValueError, match='Corrupt packed centers'):
            reader.read('t0')
    finally:
        reader.close()


def test_manifest_and_native_dataloader_shape(tmp_path):
    cfg = Config.fromfile('config/nuscenes_gaussianformer_study.py')
    calibration = dict(rotation=[1., 0., 0., 0.], translation=[0., 0., 0.])
    pose = calibration.copy()
    lidar_path = tmp_path / 'samples' / 'LIDAR_TOP' / 'frame.bin'
    lidar_path.parent.mkdir(parents=True)
    np.zeros((1, 5), dtype='<f4').tofile(lidar_path)
    data = dict(LIDAR_TOP=dict(filename=str(lidar_path.relative_to(tmp_path)),
                               calib=calibration, pose=pose))
    for sensor in ('CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT',
                   'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT'):
        path = tmp_path / 'samples' / sensor / 'frame.jpg'
        path.parent.mkdir()
        assert cv2.imwrite(str(path), np.zeros((900, 1600, 3), np.uint8))
        data[sensor] = dict(filename=str(path.relative_to(tmp_path)), pose=pose,
                            calib=dict(calibration, camera_intrinsic=np.eye(3).tolist()))
    info = dict(data=data, token='frame', timestamp=0)
    infos = tmp_path / 'infos.pkl'
    with infos.open('wb') as f:
        pickle.dump(dict(infos={'scene': [info]}, metadata=[('scene', 0)]), f)
    np.save(tmp_path / 'frame.bin.npy', np.array([[1, 2, 3, 16]]))
    lidar_map = {'samples/LIDAR_TOP/frame.bin': ('frame', 'lidar')}
    val = build_manifest(infos, tmp_path, tmp_path, 'val', lidar_map=lidar_map, workers=2)
    assert val == build_manifest(infos, tmp_path, tmp_path, 'val', lidar_map=lidar_map)
    assert val['lidar_verified'] and len(val['frames'][0]['images']) == 6
    previous_root = tmp_path / 'previous_root'
    previous_root.symlink_to(tmp_path, target_is_directory=True)
    val.update(data_root=str(previous_root), occ_root=str(previous_root))
    path = tmp_path / 'val.json'
    write_json(path, val)
    cfg.study.update(data_root=str(tmp_path), occ_path=str(tmp_path), val_infos=str(infos),
                     val_manifest=str(path))
    configure_study(cfg, 42)
    configure_study(cfg, 42)
    verify_study_inputs(cfg, ('val',))
    dataset = OPENOCC_DATASET.build(cfg.val_dataset_config)
    item = dataset[0]
    assert item['img'].shape == (6, 3, 864, 1600)
    assert item['occ_label'].shape == (200, 200, 16)
    assert item['sample_idx'] == 'frame'
    assert len([t for t in dataset.pipeline if isinstance(t, InitNuScenesCenters)]) == 1
