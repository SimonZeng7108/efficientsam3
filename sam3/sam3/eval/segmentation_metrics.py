"""Reproducible image & video segmentation quality, temporal consistency, and distillation parity metrics.

Implements standard DAVIS / SA-V evaluation metrics:
- Region Jaccard similarity (J / IoU)
- Contour / boundary accuracy (F / Boundary F1) via DAVIS boundary maps and Euclidean distance
- Combined J&F score
- Dice / F1, Pixel Precision & Recall
- Video masklet temporal IoU stability, area flicker ratio, and object persistence rate
- Student-vs-teacher distillation parity (cosine similarity, relative L2 drift, mask agreement)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt


def _to_bool_mask(mask: Any) -> np.ndarray:
    """Convert a 2D numpy array or torch.Tensor to a 2D boolean numpy array."""
    if hasattr(mask, "detach"):
        mask = mask.detach().cpu().numpy()
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D mask (H, W), got shape {arr.shape}")
    return arr > 0


def compute_mask_iou(pred_mask: Any, gt_mask: Any) -> float:
    """Compute binary mask Intersection-over-Union (Jaccard index J)."""
    pred = _to_bool_mask(pred_mask)
    gt = _to_bool_mask(gt_mask)
    if pred.shape != gt.shape:
        raise ValueError(f"Mask shape mismatch: pred {pred.shape} vs gt {gt.shape}")

    intersection = int(np.logical_and(pred, gt).sum())
    union = int(np.logical_or(pred, gt).sum())
    if union == 0:
        return 1.0
    return float(intersection / union)


def compute_mask_dice(pred_mask: Any, gt_mask: Any) -> float:
    """Compute binary mask Dice similarity coefficient (2*TP / (|P| + |G|))."""
    pred = _to_bool_mask(pred_mask)
    gt = _to_bool_mask(gt_mask)
    if pred.shape != gt.shape:
        raise ValueError(f"Mask shape mismatch: pred {pred.shape} vs gt {gt.shape}")

    pred_sum = int(pred.sum())
    gt_sum = int(gt.sum())
    if pred_sum + gt_sum == 0:
        return 1.0
    intersection = int(np.logical_and(pred, gt).sum())
    return float((2.0 * intersection) / (pred_sum + gt_sum))


def compute_pixel_precision_recall(pred_mask: Any, gt_mask: Any) -> tuple[float, float]:
    """Compute pixel-level precision and recall for a binary segmentation mask."""
    pred = _to_bool_mask(pred_mask)
    gt = _to_bool_mask(gt_mask)
    if pred.shape != gt.shape:
        raise ValueError(f"Mask shape mismatch: pred {pred.shape} vs gt {gt.shape}")

    tp = int(np.logical_and(pred, gt).sum())
    pred_pos = int(pred.sum())
    gt_pos = int(gt.sum())

    if pred_pos == 0 and gt_pos == 0:
        return 1.0, 1.0
    precision = float(tp / pred_pos) if pred_pos > 0 else 0.0
    recall = float(tp / gt_pos) if gt_pos > 0 else 0.0
    return precision, recall


def _mask_to_boundary(mask: np.ndarray) -> np.ndarray:
    """Mark in-frame label transitions, following DAVIS 2017's _seg2bmap."""
    # Anchor each comparison at the upper-left pixel. Outside the image
    # there is no neighbor, so a constant mask has no boundary.
    boundary = np.zeros_like(mask, dtype=bool)
    boundary[:, :-1] = mask[:, :-1] != mask[:, 1:]
    boundary[:-1, :] |= mask[:-1, :] != mask[1:, :]
    boundary[:-1, :-1] |= mask[:-1, :-1] != mask[1:, 1:]
    return boundary


def compute_boundary_f1(pred_mask: Any, gt_mask: Any, bound_th: float = 0.008) -> float:
    """Compute DAVIS-protocol contour accuracy (Boundary F1 score F).

    Parameters
    ----------
    pred_mask : array-like of shape (H, W)
        Predicted binary segmentation mask.
    gt_mask : array-like of shape (H, W)
        Ground-truth binary segmentation mask.
    bound_th : float, optional
        Boundary tolerance threshold. If < 1.0, interpreted as a fraction of image
        diagonal ``ceil(bound_th * sqrt(H^2 + W^2))`` (DAVIS default: 0.008);
        if >= 1.0, interpreted directly in pixels.

    Returns
    -------
    float
        Boundary F1 score in [0.0, 1.0].

    """
    pred = _to_bool_mask(pred_mask)
    gt = _to_bool_mask(gt_mask)
    if pred.shape != gt.shape:
        raise ValueError(f"Mask shape mismatch: pred {pred.shape} vs gt {gt.shape}")
    if bound_th < 0:
        raise ValueError(f"bound_th must be non-negative, got {bound_th}")

    h, w = pred.shape
    tol_px = float(math.ceil(bound_th * math.hypot(h, w))) if bound_th < 1.0 else float(bound_th)

    pred_b = _mask_to_boundary(pred)
    gt_b = _mask_to_boundary(gt)

    n_pred = np.count_nonzero(pred_b)
    n_gt = np.count_nonzero(gt_b)
    if n_pred == 0 and n_gt == 0:
        return 1.0
    if n_pred == 0 or n_gt == 0:
        return 0.0

    # Exact Euclidean distance transform from boundary pixels
    if tol_px == 0.0:
        gt_match = np.logical_and(pred_b, gt_b)
        pred_match = gt_match
    else:
        # Only distances between boundary sites matter. Cropping both maps
        # together preserves every such distance and the full-frame tolerance.
        sites = pred_b | gt_b
        rows = np.flatnonzero(sites.any(axis=1))
        cols = np.flatnonzero(sites.any(axis=0))
        region = np.s_[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
        pred_b, gt_b = pred_b[region], gt_b[region]
        pred_match = pred_b & (distance_transform_edt(~gt_b) <= tol_px)
        gt_match = gt_b & (distance_transform_edt(~pred_b) <= tol_px)

    precision = float(pred_match.sum() / n_pred)
    recall = float(gt_match.sum() / n_gt)
    if precision + recall == 0.0:
        return 0.0
    return float((2.0 * precision * recall) / (precision + recall))


def evaluate_image_masks(
    pred_masks: Sequence[Any],
    gt_masks: Sequence[Any],
    bound_th: float = 0.008,
) -> dict[str, float]:
    """Compute aggregate image segmentation metrics over a paired collection of masks.

    Returns a dictionary containing mean J (mIoU), mean F (Boundary F1), J&F, Dice,
    Precision, Recall, and sample count.
    """
    if len(pred_masks) != len(gt_masks):
        raise ValueError(f"pred_masks ({len(pred_masks)}) and gt_masks ({len(gt_masks)}) must have equal length")
    if len(pred_masks) == 0:
        raise ValueError("pred_masks and gt_masks must be non-empty")

    j_scores = []
    f_scores = []
    dice_scores = []
    precisions = []
    recalls = []

    for pred, gt in zip(pred_masks, gt_masks):
        j_scores.append(compute_mask_iou(pred, gt))
        f_scores.append(compute_boundary_f1(pred, gt, bound_th=bound_th))
        dice_scores.append(compute_mask_dice(pred, gt))
        p, r = compute_pixel_precision_recall(pred, gt)
        precisions.append(p)
        recalls.append(r)

    mean_j = float(np.mean(j_scores))
    mean_f = float(np.mean(f_scores))
    return {
        "num_masks": float(len(pred_masks)),
        "J_mean": mean_j,
        "F_mean": mean_f,
        "J_and_F": 0.5 * (mean_j + mean_f),
        "dice_mean": float(np.mean(dice_scores)),
        "precision_mean": float(np.mean(precisions)),
        "recall_mean": float(np.mean(recalls)),
    }


def evaluate_video_masklet(
    pred_sequence: Sequence[Any],
    gt_sequence: Sequence[Any] | None = None,
    bound_th: float = 0.008,
) -> dict[str, float]:
    """Evaluate a temporal sequence of binary video masks (masklet).

    Always computes reference-free temporal consistency metrics:
    - ``temporal_iou_mean``: mean IoU between consecutive frames (t, t+1)
    - ``area_flicker_ratio``: mean relative area change ``|A_{t+1} - A_t| / max(A_t, A_{t+1}, 1)``
    - ``persistence_rate``: fraction of frames with non-empty predicted masks

    When ``gt_sequence`` is provided, also computes per-frame J, F, J&F, and Dice.
    """
    n_frames = len(pred_sequence)
    if n_frames == 0:
        raise ValueError("pred_sequence must contain at least one frame")

    preds = [_to_bool_mask(m) for m in pred_sequence]
    areas = np.asarray([int(m.sum()) for m in preds], dtype=np.float64)
    persistence_rate = float(np.mean(areas > 0))

    if n_frames >= 2:
        adj_ious = [compute_mask_iou(preds[t], preds[t + 1]) for t in range(n_frames - 1)]
        flickers = [
            abs(areas[t + 1] - areas[t]) / max(areas[t], areas[t + 1], 1.0)
            for t in range(n_frames - 1)
        ]
        temporal_iou_mean = float(np.mean(adj_ious))
        area_flicker_ratio = float(np.mean(flickers))
    else:
        temporal_iou_mean = 1.0
        area_flicker_ratio = 0.0

    result: dict[str, float] = {
        "num_frames": float(n_frames),
        "temporal_iou_mean": temporal_iou_mean,
        "area_flicker_ratio": area_flicker_ratio,
        "persistence_rate": persistence_rate,
    }

    if gt_sequence is not None:
        img_metrics = evaluate_image_masks(preds, gt_sequence, bound_th=bound_th)
        result.update(
            {
                "J_mean": img_metrics["J_mean"],
                "F_mean": img_metrics["F_mean"],
                "J_and_F": img_metrics["J_and_F"],
                "dice_mean": img_metrics["dice_mean"],
            }
        )

    return result


def compute_distillation_parity(
    student_features: Any,
    teacher_features: Any,
    student_masks: Sequence[Any] | None = None,
    teacher_masks: Sequence[Any] | None = None,
) -> dict[str, float]:
    """Quantify feature-level and optional mask-level agreement between a distilled student and teacher.

    Parameters
    ----------
    student_features : array-like of shape (..., D)
        Student encoder embeddings/features (last dimension is feature dimension D).
    teacher_features : array-like of shape (..., D)
        Teacher encoder embeddings/features matching student_features shape.
    student_masks : sequence of 2D masks, optional
        Optional binary masks produced by the student model.
    teacher_masks : sequence of 2D masks, optional
        Optional reference binary masks produced by the teacher model.

    Returns
    -------
    dict of str to float
        Dictionary containing ``cosine_similarity_mean``, ``cosine_similarity_min``,
        ``relative_l2_error``, ``mse``, and (if masks provided) ``mask_agreement_iou``
        and ``mask_agreement_dice``.

    """
    if hasattr(student_features, "detach"):
        student_features = student_features.detach().cpu().numpy()
    if hasattr(teacher_features, "detach"):
        teacher_features = teacher_features.detach().cpu().numpy()

    s_arr = np.asarray(student_features, dtype=np.float64)
    t_arr = np.asarray(teacher_features, dtype=np.float64)
    if s_arr.shape != t_arr.shape:
        raise ValueError(f"Feature shape mismatch: student {s_arr.shape} vs teacher {t_arr.shape}")
    if s_arr.ndim < 1 or s_arr.size == 0:
        raise ValueError("Feature arrays must be non-empty")

    s_flat = s_arr.reshape(-1, s_arr.shape[-1])
    t_flat = t_arr.reshape(-1, t_arr.shape[-1])

    s_norm = np.linalg.norm(s_flat, axis=-1)
    t_norm = np.linalg.norm(t_flat, axis=-1)
    denom = s_norm * t_norm
    dots = np.sum(s_flat * t_flat, axis=-1)
    cos_sim = np.where(denom > 1e-12, dots / np.maximum(denom, 1e-12), 1.0)

    diff = s_arr - t_arr
    mse = float(np.mean(diff * diff))
    t_l2 = float(np.linalg.norm(t_arr))
    rel_l2 = float(np.linalg.norm(diff) / t_l2) if t_l2 > 1e-12 else float(np.linalg.norm(diff))

    result: dict[str, float] = {
        "cosine_similarity_mean": float(np.mean(cos_sim)),
        "cosine_similarity_min": float(np.min(cos_sim)),
        "relative_l2_error": rel_l2,
        "mse": mse,
    }

    if student_masks is not None and teacher_masks is not None:
        if len(student_masks) != len(teacher_masks) or len(student_masks) == 0:
            raise ValueError("student_masks and teacher_masks must be non-empty and equal length")
        ious = [compute_mask_iou(sm, tm) for sm, tm in zip(student_masks, teacher_masks)]
        dices = [compute_mask_dice(sm, tm) for sm, tm in zip(student_masks, teacher_masks)]
        result["mask_agreement_iou"] = float(np.mean(ious))
        result["mask_agreement_dice"] = float(np.mean(dices))

    return result
