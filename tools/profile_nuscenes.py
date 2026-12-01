"""Profile decoded six-camera frames through host-visible occupancy predictions."""
import argparse
from pathlib import Path
import time

import cv2
from mmengine import Config, DictAction
import numpy as np
import torch

from dataset import OPENOCC_DATASET, custom_collate_fn_temporal
from dataset.nuscenes_centers import InitNuScenesCenters
from dataset.nuscenes_depth import MetricDepthEstimator, sha256_file
from dataset.nuscenes_geometry import load_lidar_xyz
from dataset.transform_3d import LoadMultiViewImageFromFiles, LoadOccupancySurroundOcc
from misc.nuscenes_study import configure_study, environment, profile_summary, write_json


def load_profile_model(cfg, checkpoint, seed):
    from mmseg.models import build_segmentor
    import model

    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    state = torch.load(checkpoint, map_location='cpu')
    identity = state.get('run_identity')
    if (not identity or identity['config']['model'] != cfg.to_dict()['model']
            or identity['seed'] != seed
            or identity['val_manifest_sha256'] != sha256_file(cfg.study.val_manifest)):
        raise ValueError('Profile checkpoint, seed, and validation manifest must match')
    net = build_segmentor(cfg.model)
    net.load_state_dict(state['state_dict'], strict=True)
    return net.cuda().eval()


class FramePredictor:
    def __init__(self, dataset, net, estimator=None):
        self.dataset = dataset
        self.net = net
        self.estimator = estimator
        self.center_transform = next(t for t in dataset.pipeline if isinstance(t, InitNuScenesCenters))
        self.occupancy = next(t for t in dataset.pipeline if isinstance(t, LoadOccupancySurroundOcc))
        self.preprocessing = [t for t in dataset.pipeline if not isinstance(
            t, (InitNuScenesCenters, LoadOccupancySurroundOcc, LoadMultiViewImageFromFiles))]

    def read_frame(self, index):
        data = self.dataset.get_frame_info(index)
        images = [cv2.imread(path, cv2.IMREAD_UNCHANGED) for path in data['img_filename']]
        if any(image is None or image.shape != (900, 1600, 3) for image in images):
            raise ValueError(f'Expected six native nuScenes images: {data["sample_idx"]}')
        depths, scan = None, None
        if self.center_transform.mode in ('pseudo_lidar', 'hybrid') and self.estimator is None:
            if self.center_transform.center_cache is not None:
                self.center_transform.apply(data, images)
            else:
                depths = list(self.center_transform.read_depths(data, images))
        if self.center_transform.mode == 'lidar':
            scan = load_lidar_xyz(data['pts_filename'])
        return data, images, depths, scan

    @torch.inference_mode()
    def predict(self, data, images, depths=None, scan=None, diagnostics=False):
        if self.estimator is not None:
            depths = [self.estimator.predict(image) for image in images]
        data['img'] = [image.astype(np.float32) for image in images]
        data['aug_configs'] = self.dataset._sample_augmentation()
        if self.center_transform.center_cache is None or depths is not None or 'anchor_points' not in data:
            self.center_transform.apply(data, images, depths, scan)
        for transform in self.preprocessing:
            data = transform(data)
        data['occ_xyz'] = self.occupancy.xyz[..., :3]
        keys = ['img', 'projection_mat', 'image_wh', 'occ_xyz']
        if self.center_transform.mode != 'learned':
            keys.append('anchor_points')
        inputs = custom_collate_fn_temporal([{key: data[key] for key in keys}])
        inputs = {key: value.cuda() for key, value in inputs.items()}
        result = self.net(imgs=inputs.pop('img'), metas=inputs, occ_only=True,
                          center_diagnostics=diagnostics)
        occupancy = result['final_occ'][0].cpu().numpy().reshape(self.occupancy.xyz.shape[:3])
        if diagnostics:
            return occupancy, result['initial_means'][0].cpu().numpy(), result['gaussian'].means[0].cpu().numpy(), depths
        return occupancy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--py-config', default='config/nuscenes_gaussianformer_study.py')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--warmup', default=20, type=int)
    parser.add_argument('--frames', default=100, type=int)
    parser.add_argument('--depth-source')
    parser.add_argument('--depth-checkpoint')
    parser.add_argument('--cached-depth', action='store_true')
    args = parser.parse_args()
    cfg = Config.fromfile(args.py_config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    configure_study(cfg, args.seed)
    needs_depth = cfg.study.center_init in ('pseudo_lidar', 'hybrid')
    estimator = None
    if needs_depth and not args.cached_depth:
        if not args.depth_source or not args.depth_checkpoint:
            parser.error('Fresh depth timing requires --depth-source and --depth-checkpoint')
        estimator = MetricDepthEstimator(args.depth_source, args.depth_checkpoint)
    from misc.nuscenes_study import verify_study_inputs
    verify_study_inputs(cfg, ('val',), require_cache=needs_depth and args.cached_depth)
    dataset = OPENOCC_DATASET.build(cfg.val_dataset_config)
    if args.frames < 1 or args.warmup < 0 or args.frames + args.warmup > len(dataset):
        parser.error('Warm-up and timed frames must fit the validation manifest without repeats')
    model = load_profile_model(cfg, args.checkpoint, args.seed)
    predictor = FramePredictor(dataset, model, estimator)
    records = []
    warmup_keys = []
    indices = np.linspace(0, len(dataset) - 1, args.warmup + args.frames, dtype=int)
    for step, index in enumerate(indices):
        data, images, depths, scan = predictor.read_frame(index)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        predictor.predict(data, images, depths, scan)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if step < args.warmup:
            warmup_keys.append(data['sample_idx'])
        else:
            records.append(dict(sample_idx=data['sample_idx'], seconds=elapsed,
                                allocated_peak_bytes=torch.cuda.max_memory_allocated(),
                                reserved_peak_bytes=torch.cuda.max_memory_reserved(),
                                **data['center_stats']))
    depth_mode = ('cached' if args.cached_depth else 'fresh') if needs_depth else None
    if depth_mode == 'cached' and cfg.study.get('center_cache'):
        depth_mode = 'cached_centers'
    write_json(args.output, dict(environment=environment(), depth_mode=depth_mode,
                                 warmup_frames=warmup_keys, records=records,
                                 summary=profile_summary(records),
                                 checkpoint_sha256=sha256_file(args.checkpoint),
                                 validation_manifest_sha256=sha256_file(cfg.study.val_manifest)))


if __name__ == '__main__':
    main()
