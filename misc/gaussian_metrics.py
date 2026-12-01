"""Per-frame center diagnostics and additive SurroundOcc evaluation records."""
from pathlib import Path
import json

import numpy as np
from scipy.spatial import cKDTree
import torch

from dataset.nuscenes_geometry import GRID_ORIGIN, VOXEL_SIZE, in_frustum
from .metric_util import surroundocc_confusion, surroundocc_scores


def measure_centers(initial, final, labels, valid, origin=GRID_ORIGIN, resolution=VOXEL_SIZE):
    labels = np.asarray(labels)
    origin = np.asarray(origin)
    valid = np.asarray(valid, dtype=bool) & (labels != 0)
    occupied = valid & (labels != 17)
    occupied_indices = np.argwhere(occupied)
    tree = (cKDTree(origin + (occupied_indices + 0.5) * resolution)
            if len(occupied_indices) else None)
    stats = {}
    for stage, centers in (('initial', initial), ('final', final)):
        centers = np.asarray(centers)
        finite = np.isfinite(centers).all(axis=1)
        grid_coordinates = (centers - origin) / resolution
        in_grid = finite & (grid_coordinates >= 0).all(1) & (grid_coordinates < labels.shape).all(1)
        indices = tuple(np.floor(grid_coordinates[in_grid]).astype(np.int64).T)
        valid_inside = valid[indices]
        queries = centers[finite]
        l1_count = len(queries) if tree is not None else 0
        l1_sum = float(tree.query(queries, p=1)[0].sum()) if l1_count else 0.
        stats[stage] = dict(centers=len(centers), occupied_hits=int(occupied[indices].sum()),
                            invalid=int((~valid_inside).sum()), out_of_range=int((~in_grid).sum()),
                            l1_sum_m=l1_sum, l1_count=l1_count,
                            no_occupied_voxels=int(tree is None))
    return stats


def center_summary(frame_records):
    metrics = {}
    for stage in ('initial', 'final'):
        totals = {name: sum(row['centers'][stage][name] for row in frame_records)
                  for name in ('centers', 'occupied_hits', 'invalid', 'out_of_range',
                               'l1_sum_m', 'l1_count', 'no_occupied_voxels')}
        n = totals['centers']
        count = totals['l1_count']
        metrics[stage] = dict(hit_rate=totals['occupied_hits'] / n,
                              invalid_fraction=totals['invalid'] / n,
                              out_of_range_fraction=totals['out_of_range'] / n,
                              mean_nearest_l1_m=totals['l1_sum_m'] / count if count else None,
                              skipped_frames=totals['no_occupied_voxels'])
    return metrics


def frame_record(result, metas, index=0):
    prediction = result['final_occ'][index]
    labels = metas['occ_label'][index]
    valid = metas['occ_cam_mask'][index].bool()
    grid = metas['occ_xyz'][index].reshape(-1, 3)
    full = surroundocc_confusion(prediction, labels, valid)
    valid_flat = valid.flatten()
    inside = in_frustum(grid[valid_flat].cpu().numpy(), metas['projection_mat'][index].cpu().numpy(),
                         metas['image_wh'][index].cpu().numpy())
    fov = surroundocc_confusion(prediction[valid_flat], labels.flatten()[valid_flat],
                                torch.as_tensor(inside, device=valid.device))
    centers = measure_centers(result['initial_means'][index].cpu().numpy(),
                              result['gaussian'].means[index].cpu().numpy(),
                              labels.cpu().numpy(), valid.cpu().numpy())
    return dict(sample_idx=metas['sample_idx'][index], scene_token=metas['scene_token'][index],
                full=full.tolist(), in_frustum=fov.tolist(), centers=centers,
                sampling=metas['center_stats'][index])


def summarize_records(records):
    summary = {scope: surroundocc_scores(np.sum([row[scope] for row in records], axis=0))
               for scope in ('full', 'in_frustum')}
    summary['centers'] = center_summary(records)
    sampled = [row['sampling'] for row in records if 'candidate_count' in row['sampling']]
    if sampled:
        summary['sampling'] = {
            'mean_candidate_count': float(np.mean([row['candidate_count'] for row in sampled])),
            'mean_unique_fraction': float(np.mean([row['unique_fraction'] for row in sampled])),
            'fallback_frequency': float(np.mean([row['fallback'] for row in sampled])),
        }
    return summary


class FrameRecorder:
    def __init__(self, path):
        self.path = Path(path)

    def __enter__(self):
        self.stream = self.path.open('w')
        self.records = []
        return self

    def update(self, result, metas):
        for index in range(len(result['final_occ'])):
            row = frame_record(result, metas, index)
            self.records.append(row)
            self.stream.write(json.dumps(row, separators=(',', ':')) + '\n')

    def __exit__(self, *exc):
        self.stream.close()
