import numpy as np
import pytest

from dataset import NuScenesDataset
from dataset.nuscenes_geometry import (POINT_RANGE, backproject_depth, in_frustum,
                                        load_lidar_xyz, project, sample_anchor_points)
from dataset.transform_3d import ResizeCropFlipImage


def test_multicamera_calibration_and_flip():
    identity = [1., 0., 0., 0.]
    lidar = dict(filename='scan.bin', calib=dict(rotation=identity, translation=[1., 0., 0.]),
                 pose=dict(rotation=identity, translation=[10., 0., 0.]))
    intrinsics = [[100., 0., 4.], [0., 100., 3.], [0., 0., 1.]]
    dataset = object.__new__(NuScenesDataset)
    dataset.data_path = ''
    dataset.sensor_types = ['CAM_FRONT', 'CAM_BACK']
    cams = {}
    for camera, timestamp_translation in zip(dataset.sensor_types, (8., 9.)):
        cams[camera] = dict(filename=camera, calib=dict(rotation=identity, translation=[0., 1., 0.],
                                                        camera_intrinsic=intrinsics),
                            pose=dict(rotation=identity, translation=[timestamp_translation, 0., 0.]))
    meta = dataset.get_data_info(dict(data=dict(LIDAR_TOP=lidar, **cams), timestamp=1))
    depth = np.full((8, 10), np.nan, np.float32)
    depth[1, 2] = 2.
    depth[2, 3] = -2.
    depth[3, 4] = np.inf
    depth[3, 5] = 0.
    expected = [[-3.04, 0.96, 2.], [-2.04, 0.96, 2.]]
    initial_projections = meta['lidar2img'].copy()
    for projection, point in zip(initial_projections, expected):
        back = backproject_depth(depth, projection)
        np.testing.assert_allclose(back, [point], atol=1e-6)
        uv, z = project(back, projection)
        np.testing.assert_allclose(uv, [[2., 1.]], atol=1e-3)
        np.testing.assert_allclose(z, [2.])
    meta.update(img=[np.zeros((8, 10, 3), np.float32)] * 2,
                aug_configs=(2., (20, 16), (2, 4, 18, 14), True, 0.))
    ResizeCropFlipImage()(meta)
    for projection, point in zip(meta['lidar2img'], expected):
        uv, _ = project(np.array([point]), projection)
        # The released projection uses continuous image coordinates, with W - u on flip.
        np.testing.assert_allclose(uv, [[14., -2.]], atol=1e-3)
        depth_homogeneous = np.array([14. * 2, -2. * 2, 2., 1.])
        np.testing.assert_allclose((np.linalg.inv(projection) @ depth_homogeneous)[:3], point)
    assert in_frustum(np.array(expected), initial_projections, [(10, 8)] * 2).all()


def test_lidar_layout_and_exact_deterministic_sampling(tmp_path):
    path = tmp_path / 'sweep.bin'
    scan = np.array([[0, 0, 0, 1, 12], [49.75, -49, 2.5, 0.5, 1],
                     [50., 0, 0, 1, 0], [np.inf, 0, 0, 1, 0]], dtype='<f4')
    scan.tofile(path)
    points = load_lidar_xyz(path)
    sampled, stats = sample_anchor_points(points, 5, 42, 'frame')
    repeated, _ = sample_anchor_points(points, 5, 42, 'frame')
    np.testing.assert_array_equal(sampled, repeated)
    np.testing.assert_array_equal(sampled[:2], sampled[2:4])
    assert stats == dict(candidate_count=2, unique_fraction=0.4, fallback=False)
    assert sampled.dtype == np.float32 and (sampled >= 0).all() and (sampled < 1).all()
    path.write_bytes(b'broken')
    with pytest.raises(ValueError, match='five'):
        load_lidar_xyz(path)


@pytest.mark.parametrize('count', [6400, 12800, 38400])
def test_empty_fallback_is_seeded(count):
    empty = np.empty((0, 3), np.float32)
    first, stats = sample_anchor_points(empty, count, 42, 'same', POINT_RANGE)
    same, _ = sample_anchor_points(empty, count, 42, 'same')
    second, _ = sample_anchor_points(empty, count, 43, 'same')
    np.testing.assert_array_equal(first, same)
    assert first.shape == (count, 3) and not np.array_equal(first, second)
    assert stats['fallback'] and stats['candidate_count'] == 0
