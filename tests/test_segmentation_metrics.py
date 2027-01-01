"""Unit tests for sam3.eval.segmentation_metrics (image J/F/Dice, video temporal consistency, distillation parity)."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sam3"))

from sam3.eval.segmentation_metrics import (
    compute_boundary_f1,
    compute_distillation_parity,
    compute_mask_dice,
    compute_mask_iou,
    compute_pixel_precision_recall,
    evaluate_image_masks,
    evaluate_video_masklet,
)


def _square_mask(h: int, w: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    m[y0:y1, x0:x1] = True
    return m


def test_exact_and_disjoint_mask_metrics():
    gt = _square_mask(64, 64, 16, 48, 16, 48)
    empty = np.zeros((64, 64), dtype=bool)
    disjoint = _square_mask(64, 64, 0, 10, 0, 10)

    assert compute_mask_iou(gt, gt) == pytest.approx(1.0)
    assert compute_mask_dice(gt, gt) == pytest.approx(1.0)
    assert compute_boundary_f1(gt, gt) == pytest.approx(1.0)
    assert compute_pixel_precision_recall(gt, gt) == (1.0, 1.0)

    # Empty vs empty is perfect agreement by DAVIS convention
    assert compute_mask_iou(empty, empty) == pytest.approx(1.0)
    assert compute_mask_dice(empty, empty) == pytest.approx(1.0)
    assert compute_boundary_f1(empty, empty) == pytest.approx(1.0)

    # Disjoint masks
    assert compute_mask_iou(disjoint, gt) == pytest.approx(0.0)
    assert compute_mask_dice(disjoint, gt) == pytest.approx(0.0)
    assert compute_boundary_f1(disjoint, gt) == pytest.approx(0.0)


def test_davis_boundary_matches_diagonally_offset_pixels():
    # Each isolated interior pixel induces four boundary sites. The two maps
    # share one site exactly, and three sites are within one pixel of a match.
    gt = _square_mask(5, 5, 1, 2, 1, 2)
    pred = _square_mask(5, 5, 2, 3, 2, 3)
    assert compute_boundary_f1(pred, gt, bound_th=0) == pytest.approx(1 / 4)
    assert compute_boundary_f1(pred, gt) == pytest.approx(3 / 4)
    summary = evaluate_image_masks([pred], [gt])
    assert summary["J_mean"] == 0.0
    assert summary["J_and_F"] == pytest.approx(3 / 8)


def test_davis_boundary_only_counts_transitions_inside_the_image():
    # Complementary regions have the same contour, including at the frame edge.
    left = _square_mask(4, 6, 0, 4, 0, 2)
    assert compute_boundary_f1(left, ~left, bound_th=0) == 1.0
    assert compute_boundary_f1(left.T, ~left.T, bound_th=0) == 1.0
    # Neither constant mask has a contour, even though their IoU is zero.
    full = np.ones_like(left)
    assert compute_boundary_f1(full, ~full) == 1.0
    assert compute_mask_iou(full, ~full) == 0.0


def test_boundary_tolerance_uses_full_image_diagonal():
    # The contours are two pixels apart in a frame with a 250-pixel diagonal.
    gt = _square_mask(150, 200, 70, 71, 90, 91)
    pred = _square_mask(150, 200, 70, 71, 92, 93)
    assert compute_boundary_f1(pred, gt) == 1.0
    assert compute_boundary_f1(pred, gt, bound_th=1) == 0.5


def test_partial_overlap_and_torch_tensor_inputs():
    gt = _square_mask(40, 40, 10, 30, 10, 30)  # 20x20 = 400 px
    pred = _square_mask(40, 40, 10, 30, 20, 40)  # 20x20 = 400 px, overlap 20x10 = 200 px

    # Exact analytical IoU = 200 / 600 = 1/3, Dice = 400 / 800 = 0.5
    assert compute_mask_iou(torch.from_numpy(pred), torch.from_numpy(gt)) == pytest.approx(1.0 / 3.0)
    assert compute_mask_dice(torch.from_numpy(pred), torch.from_numpy(gt)) == pytest.approx(0.5)

    # Shifted by 1 pixel is within 1px boundary tolerance
    shifted_1px = _square_mask(100, 100, 20, 60, 21, 61)
    gt_100 = _square_mask(100, 100, 20, 60, 20, 60)
    assert compute_boundary_f1(shifted_1px, gt_100, bound_th=1.0) == pytest.approx(1.0)
    assert compute_boundary_f1(shifted_1px, gt_100, bound_th=0.0) < 0.8


def test_evaluate_image_and_video_masklet_metrics():
    gt_seq = [_square_mask(64, 64, 16, 40, 16 + t, 40 + t) for t in range(5)]
    # Stable prediction matching GT closely
    stable_pred = list(gt_seq)
    stable_res = evaluate_video_masklet(stable_pred, gt_seq)
    assert stable_res["J_and_F"] == pytest.approx(1.0)
    assert stable_res["persistence_rate"] == pytest.approx(1.0)
    assert stable_res["area_flicker_ratio"] == pytest.approx(0.0)
    assert stable_res["temporal_iou_mean"] > 0.85

    # Flickering prediction dropping out on frames 1 and 3
    flicker_pred = [gt_seq[0], np.zeros((64, 64), dtype=bool), gt_seq[2], np.zeros((64, 64), dtype=bool), gt_seq[4]]
    flicker_res = evaluate_video_masklet(flicker_pred)
    assert flicker_res["persistence_rate"] == pytest.approx(0.6)
    assert flicker_res["area_flicker_ratio"] == pytest.approx(1.0)
    assert flicker_res["temporal_iou_mean"] == pytest.approx(0.0)

    img_summary = evaluate_image_masks(gt_seq, gt_seq)
    assert img_summary["num_masks"] == 5.0
    assert img_summary["J_and_F"] == pytest.approx(1.0)


def test_distillation_parity_metrics():
    rng = np.random.default_rng(7)
    teacher_feat = rng.normal(size=(2, 16, 64))
    identical = compute_distillation_parity(teacher_feat, teacher_feat)
    assert identical["cosine_similarity_mean"] == pytest.approx(1.0)
    assert identical["relative_l2_error"] == pytest.approx(0.0, abs=1e-12)
    assert identical["mse"] == pytest.approx(0.0, abs=1e-12)

    noisy_student = teacher_feat + 0.05 * rng.normal(size=teacher_feat.shape)
    m1 = _square_mask(32, 32, 8, 24, 8, 24)
    parity = compute_distillation_parity(
        torch.from_numpy(noisy_student),
        torch.from_numpy(teacher_feat),
        student_masks=[m1],
        teacher_masks=[m1],
    )
    assert parity["cosine_similarity_mean"] > 0.99
    assert parity["relative_l2_error"] < 0.1
    assert parity["mask_agreement_iou"] == pytest.approx(1.0)
    assert parity["mask_agreement_dice"] == pytest.approx(1.0)


def test_validation_errors():
    with pytest.raises(ValueError, match="shape"):
        compute_mask_iou(np.zeros((10, 10)), np.zeros((10, 12)))
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_image_masks([], [])
    with pytest.raises(ValueError, match="at least one frame"):
        evaluate_video_masklet([])
