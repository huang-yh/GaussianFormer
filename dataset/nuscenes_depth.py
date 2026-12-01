"""Pinned metric depth inference and atomic native-resolution cache entries."""
import hashlib
from contextlib import nullcontext
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np


DEPTH_REVISION = '82782f58a65958dc33461d11444019576ce27237'
DEPTH_SHA256 = '9203e538d35255c90dda4b7fedb47ff33fe725497bcca3b1e53b3a65ee63f0cb'
DEPTH_SETTINGS = dict(revision=DEPTH_REVISION, weights=DEPTH_SHA256, encoder='vits',
                      input_size=518, max_depth=80, dtype='float32', schema=1)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


class MetricDepthEstimator:
    def __init__(self, source, checkpoint, device='cuda'):
        self.source = Path(source).resolve()
        self.checkpoint = Path(checkpoint)
        self.device = device
        self.model = None

    def _load(self):
        import torch

        revision = subprocess.check_output(
            ['git', '-C', str(self.source), 'rev-parse', 'HEAD'], text=True).strip()
        changes = subprocess.check_output(
            ['git', '-C', str(self.source), 'status', '--porcelain', '--untracked-files=all',
             '--', 'metric_depth', ':(exclude,glob)metric_depth/**/__pycache__/*.pyc'],
            text=True)
        if revision != DEPTH_REVISION or changes:
            raise ValueError(f'Expected clean metric depth source at {DEPTH_REVISION}: {self.source}')
        if sha256_file(self.checkpoint) != DEPTH_SHA256:
            raise ValueError(f'Depth checkpoint SHA-256 mismatch: {self.checkpoint}')
        metric_source = self.source / 'metric_depth'
        sys.path.insert(0, str(metric_source))
        write_bytecode = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        try:
            dpt = importlib.import_module('depth_anything_v2.dpt')
            if Path(dpt.__file__).resolve().parent != metric_source / 'depth_anything_v2':
                raise ImportError('A different depth_anything_v2 package is already imported')
        finally:
            sys.dont_write_bytecode = write_bytecode
            sys.path.remove(str(metric_source))
        model = dpt.DepthAnythingV2(encoder='vits', features=64,
                                    out_channels=[48, 96, 192, 384], max_depth=80)
        model.load_state_dict(torch.load(self.checkpoint, map_location='cpu'))
        self.model = model.float().to(self.device).eval()

    def predict(self, image):
        import torch

        if self.model is None:
            self._load()
        if image is None or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError('Metric depth expects a native uint8 BGR image')
        device = torch.device(self.device)
        tensor, (height, width) = self.model.image2tensor(image, DEPTH_SETTINGS['input_size'])
        cuda = device.type == 'cuda'
        matmul_tf32 = torch.backends.cuda.matmul.allow_tf32 if cuda else None
        cudnn = (torch.backends.cudnn.flags(enabled=torch.backends.cudnn.enabled,
                                           benchmark=False,
                                           deterministic=torch.backends.cudnn.deterministic,
                                           allow_tf32=False) if cuda else nullcontext())
        if cuda:
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            with torch.inference_mode(), torch.autocast(device.type, enabled=False), cudnn:
                depth = self.model(tensor.to(device, dtype=torch.float32))
                depth = torch.nn.functional.interpolate(
                    depth[:, None], (height, width), mode='bilinear', align_corners=True)[0, 0]
        finally:
            if cuda:
                torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
        return depth.cpu().numpy()


def cache_entry(cache_root, frame_key, image_path, shape, image_sha=None):
    metadata = dict(DEPTH_SETTINGS, frame=frame_key, camera=Path(image_path).parent.name,
                    filename=Path(image_path).name, shape=list(shape),
                    image_sha256=image_sha or sha256_file(image_path))
    serialized = json.dumps(metadata, sort_keys=True, separators=(',', ':'))
    key = hashlib.sha256(serialized.encode()).hexdigest()
    return Path(cache_root) / key[:2] / (key + '.npz'), serialized


def load_cached_depth(path, metadata, shape):
    try:
        with np.load(path, allow_pickle=False) as entry:
            depth = entry['depth']
            if entry['metadata'].item() != metadata:
                raise ValueError('metadata mismatch')
            if depth.dtype != np.float32 or depth.shape != tuple(shape):
                raise ValueError(f'expected float32 depth of shape {shape}')
    except FileNotFoundError:
        raise FileNotFoundError(f'Missing depth cache entry: {path}') from None
    except (OSError, ValueError, EOFError, KeyError, BadZipFile) as error:
        raise ValueError(f'Corrupt depth cache entry {path}: {error}') from error
    return depth


def write_cached_depth(path, metadata, depth):
    if depth.dtype != np.float32 or list(depth.shape) != json.loads(metadata)['shape']:
        raise ValueError('Depth output does not match cache metadata')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as output:
        temp_path = Path(output.name)
        try:
            with output:
                np.savez(output, depth=depth, metadata=metadata)
            os.replace(temp_path, path)
        finally:
            if temp_path.exists():
                temp_path.unlink()
