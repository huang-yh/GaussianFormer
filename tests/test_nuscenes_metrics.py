import numpy as np
import pytest
import torch

from misc.gaussian_metrics import measure_centers
from misc.metric_util import surroundocc_confusion, surroundocc_scores
from tools.compare_nuscenes_study import paired_delta


def test_confusion_metrics_by_hand():
    gt = torch.tensor([1, 1, 2, 17, 17, 0, 3])
    pred = torch.tensor([1, 2, 17, 1, 17, 1, 17])
    valid = torch.tensor([True] * 6 + [False])
    confusion = surroundocc_confusion(pred, gt, valid)
    assert confusion.dtype == torch.int64 and confusion.sum().item() == 5
    score = surroundocc_scores(confusion)
    assert score['per_class_iou']['barrier'] == pytest.approx(1 / 3)
    assert score['per_class_iou']['bicycle'] == 0
    assert score['per_class_iou']['bus'] is None
    assert score['semantic_miou'] == pytest.approx(1 / 6)
    assert score['occupancy_iou'] == 0.5
    assert surroundocc_scores(np.zeros((18, 18)))['occupancy_iou'] is None


def test_center_l1_hits_invalid_and_fractions_against_brute_force():
    gt = np.array([[[1, 17], [17, 0]], [[17, 17], [2, 17]]])
    valid = gt != 0
    points = np.array([[0.2, 0.1, 0.3], [0.1, 1.3, 1.1], [2., 0., 0.],
                       [1.5, 1.5, 0.5], [np.nan, 0., 0.]])
    center = measure_centers(points, points[:2], gt, valid, (0, 0, 0), 1.)
    initial = center['initial']
    assert initial['centers'] == 5 and initial['occupied_hits'] == 2
    assert initial['invalid'] == 1 and initial['out_of_range'] == 2
    assert initial['l1_count'] == 4 and initial['no_occupied_voxels'] == 0
    occupied = np.argwhere(valid & (gt != 17)) + 0.5
    brute = np.abs(points[:4, None, :] - occupied[None, :, :]).sum(-1).min(-1).sum()
    assert initial['l1_sum_m'] == pytest.approx(brute)
    skipped = measure_centers(points, points, np.full_like(gt, 17), valid, (0, 0, 0), 1.)
    assert skipped['initial']['l1_count'] == 0 and skipped['initial']['no_occupied_voxels'] == 1


def test_paired_bootstrap_uses_same_scene_draws():
    a = np.zeros((18, 18), np.int64)
    b = a.copy()
    a[1, 17], b[1, 1] = 10, 10
    learned = [dict(sample_idx=str(i), scene_token=str(i), full=a) for i in range(3)]
    pseudo = [dict(row, full=b) for row in learned]
    result = paired_delta(learned, pseudo, 'full', samples=20)
    assert result['semantic_miou']['interval_95_pp'] == [100., 100.]
    assert result['occupancy_iou']['delta_pp'] == 100.
    with pytest.raises(ValueError, match='Mismatched'):
        paired_delta(learned, pseudo[::-1], 'full')
