""" Configuration and provenance for the original GaussianFormer study."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import torch

from dataset.nuscenes_center_cache import CenterCache
from dataset.nuscenes_depth import cache_entry, load_cached_depth, sha256_file
from dataset.nuscenes_geometry import POINT_RANGE


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            with stream:
                json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
                stream.write('\n')
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()


def configure_study(cfg, seed):
    study = cfg.get('study')
    if study is None:
        return
    if study.center_init not in ('learned', 'pseudo_lidar', 'hybrid', 'lidar'):
        raise ValueError(f'Unsupported center initialization: {study.center_init}')
    if study.num_anchor not in (6400, 12800, 38400):
        raise ValueError('Use 6,400, 12,800 or 38,400 Gaussians for a study run')
    if cfg.model.lifter.type != 'GaussianLifter' or cfg.model.head.get('use_localaggprob', False):
        raise ValueError('Study configuration requires the original GaussianFormer')
    cfg.model.lifter.update(center_init=study.center_init, num_anchor=study.num_anchor,
                            pc_range=POINT_RANGE)
    cfg.model.encoder.spconv_layer.average_duplicates = True
    for split in ('train', 'val'):
        dataset = cfg[f'{split}_dataset_config']
        if study.data_root:
            dataset.data_root = study.data_root
        if study[f'{split}_infos']:
            dataset.imageset = study[f'{split}_infos']
        dataset.frame_manifest = study[f'{split}_manifest']
        if split == 'train' and study.get('checkpoint_interval', 0):
            dataset.augmentation_seed = seed
        dataset.return_keys = ['img', 'projection_mat', 'image_wh', 'occ_label', 'occ_xyz',
                               'occ_cam_mask', 'sample_idx', 'scene_token', 'center_stats']
        for transform in dataset.pipeline:
            if transform['type'] == 'LoadOccupancySurroundOcc' and study.occ_path:
                transform.occ_path = study.occ_path
        dataset.pipeline = [t for t in dataset.pipeline if t['type'] != 'InitNuScenesCenters']
        dataset.pipeline.insert(1, dict(type='InitNuScenesCenters', mode=study.center_init,
                                        num_anchor=study.num_anchor, seed=seed,
                                        cache_root=study.depth_cache,
                                        center_cache=study.get('center_cache')))
        if study.center_init != 'learned':
            dataset.return_keys.append('anchor_points')


def read_manifest(path):
    with open(path) as stream:
        return json.load(stream)


def verify_study_inputs(cfg, splits, require_cache=True):
    study = cfg.study
    manifests = []
    for split in splits:
        dataset = cfg[f'{split}_dataset_config']
        if not dataset.frame_manifest:
            raise ValueError(f'Set study.{split}_manifest to a frozen {split} manifest')
        manifest = read_manifest(dataset.frame_manifest)
        if manifest['split'] != split or not manifest['frames']:
            raise ValueError(f'Expected a nonempty frozen {split} manifest')
        if manifest['infos_sha256'] != sha256_file(dataset.imageset):
            raise ValueError(f'Info pickle changed for {split}')
        if study.center_init == 'lidar' and not manifest['lidar_verified']:
            raise ValueError(f'{split} manifest lacks verified LIDAR_TOP keyframe mapping')
        if not Path(dataset.data_root).samefile(manifest['data_root']):
            raise ValueError(f'{split} manifest and configured data root differ')
        labels = next(item['occ_path'] for item in dataset.pipeline
                      if item['type'] == 'LoadOccupancySurroundOcc')
        if not Path(labels).samefile(manifest['occ_root']):
            raise ValueError(f'{split} manifest and configured SurroundOcc root differ')
        manifests.append(manifest)
    if len(manifests) == 2:
        scene_sets = [{row['scene_token'] for row in manifest['frames']} for manifest in manifests]
        if scene_sets[0] & scene_sets[1]:
            raise ValueError('Train/validation manifests overlap at the scene level')
    if require_cache and study.center_init in ('pseudo_lidar', 'hybrid'):
        if study.get('center_cache'):
            transform = next(t for t in cfg[f'{splits[0]}_dataset_config'].pipeline
                             if t['type'] == 'InitNuScenesCenters')
            count = study.num_anchor // 2 if study.center_init == 'hybrid' else study.num_anchor
            cache = CenterCache(study.center_cache, study.center_init, count, transform['seed'], POINT_RANGE)
            try:
                for split, manifest in zip(splits, manifests):
                    cache.validate_split(split, sha256_file(study[f'{split}_manifest']), manifest['frames'])
            finally:
                cache.close()
            return
        if not study.cache_manifest or not study.depth_cache:
            raise ValueError('Set the depth cache root and preflighted cache manifest')
        cache = read_manifest(study.cache_manifest)
        if not Path(study.depth_cache).samefile(cache['cache_root']):
            raise ValueError('Cache manifest and configured depth root differ')
        for manifest in manifests:
            for frame in manifest['frames']:
                for image in frame['images']:
                    key = image['sha256'] + ':' + frame['sample_idx'] + ':' + image['path']
                    entry, metadata = cache_entry(study.depth_cache, frame['sample_idx'],
                                                  image['path'], image['shape'], image['sha256'])
                    if cache['entries'].get(key) != entry.name:
                        raise ValueError(f'Depth cache manifest has no validated entry for {key}')
                    # Preflight the exact payload even if cache files have changed since creation.
                    load_cached_depth(entry, metadata, image['shape'])


def environment():
    components = dict(torch=torch.__version__, cuda=torch.version.cuda,
                      cudnn=torch.backends.cudnn.version())
    for name in ('mmcv', 'mmengine', 'spconv', 'numpy', 'scipy'):
        module = importlib.import_module(name)
        components[name] = module.__version__
    extensions = {}
    from model.encoder.gaussian_encoder.ops import deformable_aggregation_ext
    from local_aggregate import _C as splat
    for module in (deformable_aggregation_ext, splat):
        extensions[module.__name__] = dict(sha256=sha256_file(module.__file__), path=module.__file__)
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    return dict(software=components, extensions=extensions, gpu=device.name,
                capability=[device.major, device.minor], memory_bytes=device.total_memory,
                torch_build=torch.__config__.show(), slurm_job_id=os.environ.get('SLURM_JOB_ID'))


def run_identity(cfg, seed):
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    paths = subprocess.check_output(
        ['git', 'ls-files', '-z', '--cached', '--others', '--exclude-standard', '--',
         'config', 'dataset', 'misc', 'model', 'loss', 'train.py', 'eval.py'],
        text=True).split('\0')
    source = hashlib.sha256()
    for path in sorted(set(paths) - {''}):
        if Path(path).is_file():
            source.update(f'{path}\0{sha256_file(path)}\n'.encode())
    config = cfg.to_dict()
    config.pop('work_dir', None)
    train_manifest = read_manifest(cfg.study.train_manifest)
    identity = dict(seed=seed, config=config, revision=revision, source_sha256=source.hexdigest(),
                train_manifest_sha256=sha256_file(cfg.study.train_manifest),
                val_manifest_sha256=sha256_file(cfg.study.val_manifest),
                train_frames=len(train_manifest['frames']), train_source_size=train_manifest['source_size'],
                cache_manifest_sha256=(sha256_file(cfg.study.cache_manifest)
                                       if cfg.study.cache_manifest else None),
                initial_checkpoint_sha256=sha256_file(cfg.load_from) if cfg.load_from else None)
    if cfg.study.get('center_cache') and cfg.study.center_init in ('pseudo_lidar', 'hybrid'):
        identity['center_cache_sha256'] = sha256_file(cfg.study.center_cache)
    return identity


def verify_work_directory(work_dir, identity):
    metadata = Path(work_dir) / 'run.json'
    if metadata.exists():
        known = read_manifest(metadata)['identity']
        if known != json.loads(json.dumps(identity)):
            raise ValueError(f'Work directory belongs to a different study run: {work_dir}')


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state_all(state['cuda'])


def save_study_checkpoint(work_dir, name, state, sample_order=None):
    """Publish complete checkpoint contents before switching the resume link."""
    work_dir = Path(work_dir)
    path = work_dir / name
    with TemporaryDirectory(prefix='.checkpoint-', dir=work_dir) as temporary:
        pending = Path(temporary) / name
        torch.save(state, pending)
        os.replace(pending, path)
        if sample_order is not None:
            write_json(path.with_suffix('.pth.json'), dict(sha256=sha256_file(path)))
            write_json(work_dir / f'{path.stem}_sample_order.json', sample_order)
        link = Path(temporary) / 'latest.pth'
        link.symlink_to(name)
        os.replace(link, work_dir / 'latest.pth')


def profile_summary(records):
    elapsed = np.asarray([record['seconds'] for record in records])
    result = dict(frames=len(records), median_seconds=float(np.median(elapsed)),
                  p95_seconds=float(np.percentile(elapsed, 95)),
                  frames_per_second=float(len(elapsed) / elapsed.sum()))
    for key in records[0]:
        if key.endswith('_bytes'):
            result[key] = max(row[key] for row in records)
        elif key.endswith('_seconds'):
            values = [row[key] for row in records]
            result['median_' + key] = float(np.median(values))
            result['p95_' + key] = float(np.percentile(values, 95))
    if 'candidate_count' in records[0]:
        for key in ('candidate_count', 'unique_fraction'):
            result['mean_' + key] = float(np.mean([row[key] for row in records]))
        result['fallback_frequency'] = float(np.mean([row['fallback'] for row in records]))
    return result
