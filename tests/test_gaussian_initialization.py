import itertools

import pytest
import torch

from dataset.nuscenes_geometry import POINT_RANGE
from model.lifter.gaussian_lifter import GaussianLifter


@pytest.mark.parametrize('count,mode', itertools.product(
    (6400, 12800, 38400), ('learned', 'pseudo_lidar', 'hybrid', 'lidar')))
def test_center_modes_counts_values_and_gradients(count, mode):
    kwargs = dict(num_anchor=count, embed_dims=8, feat_grad=False, semantics=True,
                  semantic_dim=17, pc_range=POINT_RANGE)
    torch.manual_seed(42)
    baseline = GaussianLifter(**kwargs)
    torch.manual_seed(42)
    lifter = GaussianLifter(**kwargs, center_init=mode)
    point_count = count // 2 if mode == 'hybrid' else count
    points = torch.linspace(0., 1., point_count * 3, dtype=torch.float32).reshape(1, point_count, 3)
    outputs = lifter([torch.empty(1, 0)], dict(anchor_points=points), center_diagnostics=True)
    actual = outputs['representation'][0]
    assert len(actual) == count and not outputs['rep_features'].requires_grad
    torch.testing.assert_close(actual[:, 3:], baseline.anchor[:, 3:])
    torch.testing.assert_close(outputs['anchor_init'], baseline.anchor)
    bounds = torch.tensor(POINT_RANGE)
    if mode != 'learned':
        decoded = outputs['initial_means'][:, -point_count:]
        expected = points * (bounds[3:] - bounds[:3]) + bounds[:3]
        assert ((decoded - expected).abs().amax((0, 1)) < torch.tensor([0.0101, 0.0101, 0.00081])).all()
        interior = (points > 0.001) & (points < 0.999)
        torch.testing.assert_close(decoded[interior], expected[interior], atol=3e-5, rtol=0)
    if mode in ('learned', 'hybrid'):
        n = count if mode == 'learned' else count // 2
        torch.testing.assert_close(actual[:n, :3], baseline.anchor[:n, :3])
    count_with_xyz_grad = {'learned': count, 'hybrid': count // 2}.get(mode, 0)
    actual.sum().backward()
    grad = lifter.anchor.grad
    assert (grad[:count_with_xyz_grad, :3] == 1).all()
    assert (grad[count_with_xyz_grad:, :3] == 0).all()
    assert (grad[:, 3:] == 1).all()


def test_legacy_point_initialization_still_uses_frozen_anchor_table():
    lifter = GaussianLifter(2, 4, pts_init=True, anchor_grad=False)
    points = torch.tensor([[[0.1, 0.3, 0.7], [0.7, 0.4, 0.2]]])
    output = lifter([torch.zeros(1)], dict(anchor_points=points))['representation']
    torch.testing.assert_close(output[..., :3].sigmoid(), points)
    torch.testing.assert_close(output[0, :, 3:], lifter.anchor[:, 3:])
    assert not lifter.anchor.requires_grad
