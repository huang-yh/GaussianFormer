"""Render headless six-view depth/center overlays and shared-frame occupancy panels."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mmengine import Config
import numpy as np

from dataset import OPENOCC_DATASET
from dataset.nuscenes_depth import MetricDepthEstimator
from dataset.nuscenes_geometry import GRID_ORIGIN, VOXEL_SIZE, load_lidar_xyz, project
from misc.nuscenes_study import configure_study, read_manifest, verify_study_inputs
from tools.profile_nuscenes import FramePredictor, load_profile_model


def overlay(ax, image, points, projection, label):
    ax.imshow(image[..., ::-1])
    uv, depth = project(points, projection)
    height, width = image.shape[:2]
    mask = ((depth > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < width)
            & (uv[:, 1] >= 0) & (uv[:, 1] < height))
    ax.scatter(uv[mask, 0], uv[mask, 1], c=depth[mask], s=1, alpha=0.6,
               cmap='plasma', vmin=0, vmax=60, linewidths=0)
    ax.set(xlim=(0, width), ylim=(height, 0), ylabel=label)
    ax.set_xticks([])
    ax.set_yticks([])


def render_views(path, names, images, projections, depths, initial, final, occupied, scan=None):
    rows = 4 + (depths is not None) + (scan is not None)
    fig, axes = plt.subplots(rows, len(names), figsize=(19, rows * 2.1), layout='constrained')
    for camera, (name, image, projection) in enumerate(zip(names, images, projections)):
        axes[0, camera].set_title(name[4:])
        axes[0, camera].imshow(image[..., ::-1])
        axes[0, camera].set_xticks([])
        axes[0, camera].set_yticks([])
        row = 1
        if depths is not None:
            depth_plot = axes[row, camera].imshow(depths[camera], cmap='plasma', vmin=0, vmax=60)
            axes[row, camera].set_xticks([])
            axes[row, camera].set_yticks([])
            if camera == 0:
                axes[row, camera].set_ylabel('Depth (m)')
            row += 1
        overlay(axes[row, camera], image, initial, projection, 'Initial' if camera == 0 else '')
        overlay(axes[row + 1, camera], image, final, projection, 'Refined' if camera == 0 else '')
        overlay(axes[row + 2, camera], image, occupied, projection,
                'Occupied voxels' if camera == 0 else '')
        if scan is not None:
            overlay(axes[row + 3, camera], image, scan, projection, 'LiDAR' if camera == 0 else '')
    if depths is not None:
        fig.colorbar(depth_plot, ax=axes[1].tolist(), orientation='vertical', shrink=0.7, label='m')
    fig.savefig(path, dpi=140)
    plt.close(fig)


def render_occupancy(path, label, valid, predictions):
    fig, axes = plt.subplots(len(predictions) + 1, 1, figsize=(6, 5 * (len(predictions) + 1)),
                            squeeze=False, layout='constrained')
    for ax, (name, volume) in zip(axes[:, 0], [('SurroundOcc', label), *predictions]):
        mask = valid & (volume != 0) & (volume != 17)
        highest = np.where(mask, np.arange(mask.shape[-1]), -1).max(axis=-1)
        semantic = np.take_along_axis(volume, np.maximum(highest, 0)[..., None], axis=-1)[..., 0]
        cells = np.ma.masked_where(highest < 0, semantic)
        x, y = GRID_ORIGIN[:2]
        ax.imshow(cells.T, origin='lower', interpolation='nearest', vmin=1, vmax=16, cmap='tab20',
                  extent=(x, x + mask.shape[0] * VOXEL_SIZE, y, y + mask.shape[1] * VOXEL_SIZE))
        ax.set(title=name, xlabel='LiDAR x (m)', ylabel='LiDAR y (m)')
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', nargs=3, action='append', required=True,
                        metavar=('LABEL', 'RESOLVED_CONFIG', 'CHECKPOINT'))
    parser.add_argument('--frame', action='append', type=int, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--depth-source')
    parser.add_argument('--depth-checkpoint')
    args = parser.parse_args()
    if bool(args.depth_source) != bool(args.depth_checkpoint):
        parser.error('Supply both metric depth assets for depth panels')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = {index: [] for index in args.frame}
    targets = {}
    estimator = None
    for label, config, checkpoint in args.run:
        cfg = Config.fromfile(config)
        configure_study(cfg, args.seed)
        verify_study_inputs(cfg, ('val',))
        lidar_verified = read_manifest(cfg.study.val_manifest)['lidar_verified']
        dataset = OPENOCC_DATASET.build(cfg.val_dataset_config)
        predictor = FramePredictor(dataset, load_profile_model(cfg, checkpoint, args.seed))
        needs_depth = cfg.study.center_init in ('pseudo_lidar', 'hybrid')
        if needs_depth and args.depth_source and estimator is None:
            estimator = MetricDepthEstimator(args.depth_source, args.depth_checkpoint)
        for index in args.frame:
            data, images, depths, scan = predictor.read_frame(index)
            projections = data['lidar2img'].copy()
            sample = data['sample_idx']
            if index not in targets:
                targets[index] = (sample, predictor.occupancy(data))
            elif targets[index][0] != sample:
                raise ValueError(f'Frame {index} does not match across checkpoints')
            occupancy, initial, final, depths = predictor.predict(
                data, images, depths, scan, diagnostics=True)
            if needs_depth and estimator is not None and depths is None:
                # Keep the prediction on the evaluated packed centers. These
                # native depth maps are for the image panels.
                depths = [estimator.predict(image) for image in images]
            if scan is None and lidar_verified:
                scan = load_lidar_xyz(data['pts_filename'])
            gt = targets[index][1]
            occupied = gt['occ_xyz'][gt['occ_cam_mask'] & (gt['occ_label'] != 17)]
            output[index].append((label, occupancy))
            safe_label = ''.join(c if c.isalnum() else '_' for c in label)
            render_views(args.output_dir / f'{index}_{safe_label}_views.png', dataset.sensor_types,
                         images, projections, depths, initial, final, occupied, scan)
        del predictor
    for index, (_, gt) in targets.items():
        render_occupancy(args.output_dir / f'{index}_occupancy.png', gt['occ_label'],
                         gt['occ_cam_mask'], output[index])


if __name__ == '__main__':
    main()
