import torch
import pytest

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


def test_original_splat_values_and_gradients():
    from local_aggregate import LocalAggregator

    agg = LocalAggregator(scale_multiplier=3, H=4, W=4, D=4, pc_min=[0., 0., 0.],
                          grid_size=1.).cuda()
    points = torch.tensor([[[1.5, 1.5, 1.5], [2.5, 2.5, 1.5]]], device='cuda')
    means = torch.tensor([[[1.2, 1.4, 1.6], [2.3, 2.1, 2.2]]], device='cuda',
                         requires_grad=True)
    opacity = torch.tensor([[0.7, 0.9]], device='cuda', requires_grad=True)
    semantic = (torch.arange(36, device='cuda', dtype=torch.float32) / 50).reshape(1, 2, 18)
    semantic.requires_grad_()
    packed = torch.tensor([[[1., 1.3, 0.6, 0.05, 0.08, -0.06],
                            [1.2, 0.9, 1.6, -0.04, 0.06, 0.1]]],
                          device='cuda', requires_grad=True)
    xx, yy, zz, xy, yz, xz = packed.unbind(-1)
    cov = torch.stack([xx, xy, xz, xy, yy, yz, xz, yz, zz], dim=-1).unflatten(-1, (3, 3))
    scale = torch.ones_like(means)
    out = agg(points, means, opacity, semantic, scale, cov)
    d = points[:, :, None] - means[:, None]
    exponent = -0.5 * torch.einsum('bnki,bkij,bnkj->bnk', d, cov, d)
    ref = ((exponent.exp() * opacity[:, None])[..., None] * semantic[:, None]).sum(2)[0]
    torch.testing.assert_close(out, ref)
    variables = (means, opacity, semantic, packed)
    weights = torch.linspace(0.2, 1.5, out.numel(), device='cuda').reshape_as(out)
    actual = torch.autograd.grad(out, variables, weights, retain_graph=True)
    expected = torch.autograd.grad(ref, variables, weights)
    for gradient, expected_gradient in zip(actual, expected):
        torch.testing.assert_close(gradient, expected_gradient, atol=1e-5, rtol=1e-4)


def test_deformable_aggregation_backward():
    from model.encoder.gaussian_encoder.ops.deformable_aggregation import DeformableAggregationFunction

    features = torch.arange(8, device='cuda', dtype=torch.float32).view(1, 1, 4, 2).requires_grad_()
    shape = torch.tensor([[2, 2]], device='cuda')
    start = torch.tensor([0], device='cuda')
    locations = torch.tensor([[[[0.5, 0.5]]]], device='cuda', requires_grad=True)
    weights = torch.ones(1, 1, 1, 1, 1, device='cuda', requires_grad=True)
    out = DeformableAggregationFunction.apply(features, shape, start, locations, weights)
    torch.testing.assert_close(out.reshape(-1), torch.tensor([3., 4.], device='cuda'))
    out.sum().backward()
    for x in (features, locations, weights):
        assert x.grad.isfinite().all() and x.grad.abs().sum() > 0


@pytest.mark.parametrize('average_duplicates', [False, True])
def test_sparse_convolution_backward(average_duplicates):
    import model
    from model.encoder.gaussian_encoder.spconv3d_module import SparseConv3D

    layer = SparseConv3D(2, 2, [0., 0., 0., 4., 4., 4.], [1., 1., 1.],
                         kernel_size=1, xyz_activation='identity',
                         average_duplicates=average_duplicates).cuda()
    features = torch.tensor([[[1., 3.], [3., 5.], [6., 7.]]], device='cuda', requires_grad=True)
    second = [0.375, 0.325, 0.45] if average_duplicates else [0.375, 0.575, 0.45]
    anchors = torch.tensor([[[0.3, 0.45, 0.375], second, [0.525, 0.525, 0.525]]], device='cuda')
    output = layer(features, anchors)
    if average_duplicates:
        averaged = torch.stack((features[:, :2].mean(1), features[:, 2]), dim=1)
        reference = layer(averaged, anchors[:, [0, 2]])
        torch.testing.assert_close(output, reference[:, [0, 0, 1]])
        expected = torch.autograd.grad((reference[:, 0] * 2 + reference[:, 1]).sum(), features)[0]
    output.sum().backward()
    assert features.grad.isfinite().all() and features.grad.abs().sum() > 0
    if average_duplicates:
        torch.testing.assert_close(features.grad, expected)


@pytest.mark.parametrize('center_init', ['learned', 'pseudo_lidar', 'hybrid', 'lidar'])
def test_reduced_original_model_and_checkpoint(tmp_path, center_init):
    from mmengine import Config
    from mmseg.models import build_segmentor
    import model
    from dataset.transform_3d import LoadOccupancySurroundOcc

    cfg = Config.fromfile('config/nuscenes_gs25600_solid.py')
    torch.manual_seed(42)
    cfg.model.lifter.num_anchor = 16
    limits = [-4., -4., -2., 4., 4., 2.]
    for module in (cfg.model.encoder.refine_layer, cfg.model.encoder.spconv_layer,
                   cfg.model.encoder.deformable_model.kps_generator):
        module.pc_range = limits
    cfg.model.head.empty_args.mean = [0., 0., 0.]
    cfg.model.head.empty_args.scale = [8., 8., 4.]
    cfg.model.head.cuda_kwargs.update(H=16, W=16, D=8, pc_min=limits[:3])
    if center_init != 'learned':
        cfg.model.lifter.update(center_init=center_init, pc_range=limits)
        cfg.model.encoder.spconv_layer.average_duplicates = True
    net = build_segmentor(cfg.model).cuda()
    net.init_weights()
    images = torch.randn(1, 6, 3, 64, 64, device='cuda')
    projection = torch.eye(4, device='cuda').view(1, 1, 4, 4).repeat(1, 6, 1, 1)
    projection[..., 2, 3] = 4.
    projection[..., 0, 3] = 4.
    projection[..., 1, 3] = 4.
    grid = LoadOccupancySurroundOcc('', semantic=True).get_meshgrid(limits, (16, 16, 8), 0.5)
    meta = dict(projection_mat=projection, image_wh=images.new_full((1, 6, 2), 64),
                occ_xyz=torch.from_numpy(grid)[None].cuda())
    if center_init != 'learned':
        point_count = 8 if center_init == 'hybrid' else 16
        points = images.new_full((1, point_count, 3), 0.5)
        points[..., 0] = torch.linspace(0.25, 0.75, point_count, device='cuda')
        meta['anchor_points'] = points
    target = torch.full((1, 16, 16, 8), 17, device='cuda', dtype=torch.long)
    target[:, 7:9, 7:9, 3:5] = 4
    regular = dict(meta, occ_label=target, occ_cam_mask=torch.ones_like(target, dtype=torch.bool))
    result = net(imgs=images, metas=regular)
    loss = torch.nn.functional.cross_entropy(result['pred_occ'][-1], target.flatten(1))
    loss.backward()
    assert loss.isfinite() and net.lifter.anchor.grad.isfinite().all()
    trainable = {'learned': 16, 'hybrid': 8}.get(center_init, 0)
    if trainable:
        assert net.lifter.anchor.grad[:trainable, :3].abs().sum() > 0
    assert (net.lifter.anchor.grad[trainable:, :3] == 0).all()
    path = tmp_path / 'smoke.pth'
    torch.save(net.state_dict(), path)
    net.eval()
    with torch.no_grad():
        expected = net(imgs=images, metas=regular)['final_occ']
        net.load_state_dict(torch.load(path, map_location='cpu'), strict=True)
        actual = net(imgs=images, metas=meta, occ_only=True)['final_occ']
    torch.testing.assert_close(actual, expected)


def test_real_manifest_checkpoint_and_label_free_profile(tmp_path):
    """Set GAUSSIANFORMER_REAL_SMOKE_CONFIG to a configured study recipe."""
    import os
    from mmengine import Config
    from mmengine.runner import set_random_seed
    from mmseg.models import build_segmentor
    from dataset import get_dataloader
    from misc.nuscenes_study import configure_study, verify_study_inputs
    from tools.profile_nuscenes import FramePredictor
    import model

    config = os.environ.get('GAUSSIANFORMER_REAL_SMOKE_CONFIG')
    if not config:
        pytest.skip('A verified real validation manifest is required')
    set_random_seed(42)
    cfg = Config.fromfile(config)
    configure_study(cfg, 42)
    verify_study_inputs(cfg, ('val',))
    _, loader = get_dataloader(cfg.train_dataset_config, cfg.val_dataset_config,
                              cfg.train_loader, cfg.val_loader, val_only=True)
    loader.dataset.test_mode = True
    batch = next(iter(loader))
    assert batch['img'].shape == (1, 6, 3, 864, 1600)
    assert batch['occ_label'].shape == (1, 200, 200, 16)
    batch = {key: value.cuda() if isinstance(value, torch.Tensor) else value
             for key, value in batch.items()}
    images = batch.pop('img')
    net = build_segmentor(cfg.model).cuda()
    net.init_weights()
    optimizer = torch.optim.AdamW(net.parameters(), lr=2e-4)
    losses = []
    for _ in range(4):
        optimizer.zero_grad()
        output = net(imgs=images, metas=batch)
        mask = batch['occ_cam_mask'].flatten(1)
        target = batch['occ_label'].flatten(1).masked_fill(~mask, -100)
        loss = torch.nn.functional.cross_entropy(output['pred_occ'][-1], target)
        assert loss.isfinite()
        loss.backward()
        xyz_grad = net.lifter.anchor.grad[:, :3]
        assert xyz_grad.isfinite().all()
        if cfg.study.center_init in ('learned', 'hybrid'):
            assert xyz_grad.abs().sum() > 0
        optimizer.step()
        losses.append(loss.item())
        del output, loss
    assert min(losses[1:]) < losses[0]
    path = tmp_path / 'real_smoke.pth'
    torch.save(dict(state_dict=net.state_dict(), optimizer=optimizer.state_dict()), path)
    net.eval()
    with torch.inference_mode():
        reference = net(imgs=images, metas=batch)['final_occ'][0].reshape(200, 200, 16)
    net.load_state_dict(torch.load(path, map_location='cpu')['state_dict'], strict=True)
    predictor = FramePredictor(loader.dataset, net)
    data, native, depths, scan = predictor.read_frame(0)
    torch.cuda.synchronize()
    occupancy = predictor.predict(data, native, depths, scan)
    torch.cuda.synchronize()
    torch.testing.assert_close(torch.from_numpy(occupancy), reference.cpu())


def test_real_metric_depth_matches_cache():
    import os
    from mmengine import Config
    from dataset import OPENOCC_DATASET
    from dataset.nuscenes_depth import MetricDepthEstimator
    from misc.nuscenes_study import configure_study
    from tools.profile_nuscenes import FramePredictor
    import numpy as np
    from copy import deepcopy

    config = os.environ.get('GAUSSIANFORMER_REAL_SMOKE_CONFIG')
    source = os.environ.get('GAUSSIANFORMER_DEPTH_SOURCE')
    checkpoint = os.environ.get('GAUSSIANFORMER_DEPTH_CHECKPOINT')
    if not (config and source and checkpoint):
        pytest.skip('A real manifest and pinned depth assets are required')
    cfg = Config.fromfile(config)
    cfg.study.center_init = 'pseudo_lidar'
    configure_study(cfg, 42)
    dataset = OPENOCC_DATASET.build(cfg.val_dataset_config)
    predictor = FramePredictor(dataset, None)
    data, images, cached, _ = predictor.read_frame(0)
    estimator = MetricDepthEstimator(source, checkpoint)
    fresh = [estimator.predict(image) for image in images]
    for a, b in zip(cached, fresh):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)
    cached_result = predictor.center_transform.apply(deepcopy(data), images, depths=cached)
    fresh_result = predictor.center_transform.apply(deepcopy(data), images, depths=fresh)
    np.testing.assert_allclose(cached_result['anchor_points'], fresh_result['anchor_points'],
                               rtol=1e-6, atol=1e-6)
