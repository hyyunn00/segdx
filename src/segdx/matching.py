"""Greedy one-to-one GT<->prediction instance matching.

``_one_to_one_match`` is ported verbatim from
``segdiag/src/segdiag/core/matching.py`` (source repo: ../segdiag, copied
on 2026-07-29) -- segdx spec §2.3 notes it has already been line-by-line
verified to agree with ``compute_object_metrics`` in
``vendor/metrics.py``. Everything downstream of it here is new: segdx
spec §4.3 requires running this greedy matcher *twice* per (sample,
model) -- once over every labeled component (``matched_all``) and once
restricted to ``size_class == "in_range"`` components (``matched_filtered``)
-- instead of computing it once and filtering rows afterwards, because
filtering changes which pairs *can* match, not just which rows get
counted.
"""

from __future__ import annotations

from typing import Dict, Set, Tuple

import numpy as np
from scipy import ndimage

#: IoU threshold at/above which a prediction claims a GT instance as a
#: match. Identical to the ``min_iou`` default in
#: ``vendor/metrics.py::compute_object_metrics``.
TP_IOU_THRESHOLD = 0.5


def _one_to_one_match(
    gt_labels: np.ndarray, pr_labels: np.ndarray, min_iou: float = TP_IOU_THRESHOLD
) -> Tuple[Set[int], Set[int], Dict[int, int]]:
    """Greedy one-to-one GT<->prediction matching - same algorithm,
    iteration order, and threshold as ``vendor/metrics.py``'s
    ``compute_object_metrics``: walk predictions in label order, and for
    each one claim the first not-yet-claimed GT instance whose IoU meets
    ``min_iou``.

    Returns ``(matched_gt_ids, matched_pr_ids, pairs)``, where ``pairs``
    maps ``gt_id -> pr_id`` for every claimed pair.

    Every mask/overlap computation below is restricted to a prediction
    instance's own bounding box (via ``scipy.ndimage.find_objects``, one
    ``O(N)`` pass) rather than indexing the full ``gt_labels``/``pr_labels``
    arrays per instance, since a match can only ever occur inside that
    prediction's own extent.
    """
    num_pr = int(pr_labels.max())
    if num_pr == 0:
        return set(), set(), {}

    pr_areas = np.bincount(pr_labels.ravel())
    gt_areas = np.bincount(gt_labels.ravel())
    pr_bboxes = ndimage.find_objects(pr_labels)

    matched_gt_ids: Set[int] = set()
    matched_pr_ids: Set[int] = set()
    pairs: Dict[int, int] = {}

    for pr_id in range(1, num_pr + 1):
        bbox = pr_bboxes[pr_id - 1]
        if bbox is None:  # no voxels with this label (can't happen for a
            continue  # dense 1..num_pr range, but find_objects allows gaps)

        pr_crop = pr_labels[bbox]
        gt_crop = gt_labels[bbox]
        pr_mask = pr_crop == pr_id
        overlapping_gt_ids = np.unique(gt_crop[pr_mask])
        for gt_id in overlapping_gt_ids:
            if gt_id == 0 or gt_id in matched_gt_ids:
                continue
            gt_mask = gt_crop == gt_id
            intersection = np.logical_and(pr_mask, gt_mask).sum()
            union = pr_areas[pr_id] + gt_areas[gt_id] - intersection
            iou = intersection / union if union else 0.0
            if iou >= min_iou:
                matched_gt_ids.add(int(gt_id))
                matched_pr_ids.add(pr_id)
                pairs[int(gt_id)] = pr_id
                break

    return matched_gt_ids, matched_pr_ids, pairs
