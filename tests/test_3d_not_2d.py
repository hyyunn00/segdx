"""segdx spec §10 regression test: a cell spanning multiple z-slices must
be labeled as ONE 3D instance, not once per slice. Guards against
regressing to slice-wise labeling (segdiag's original bug, fixed via
stacking the full volume before calling `compute_object_metrics` once --
see vendor/metrics.py's [FIX #2] comment).
"""

from __future__ import annotations

import numpy as np

from segdx.labeling import extract_components, label_volume


def test_multi_slice_cell_is_one_3d_instance():
    gt = np.zeros((10, 20, 20), dtype=np.uint8)
    gt[1:5, 5:10, 5:10] = 1  # spans z=1..4 (4 slices), same xy footprint

    labels = label_volume(gt, connectivity=26)

    assert labels.max() == 1, "a single object spanning 4 z-slices must yield exactly 1 instance"

    components = extract_components(labels)
    assert len(components) == 1
    assert components.iloc[0]["volume_voxel"] == 4 * 5 * 5


def test_two_disconnected_multi_slice_cells_are_two_instances():
    gt = np.zeros((10, 20, 20), dtype=np.uint8)
    gt[1:5, 5:10, 5:10] = 1
    gt[1:5, 14:18, 14:18] = 1  # disjoint from the first cell in xy too

    labels = label_volume(gt, connectivity=26)
    assert labels.max() == 2

    components = extract_components(labels)
    assert len(components) == 2
    assert set(components["volume_voxel"]) == {4 * 5 * 5, 4 * 4 * 4}


def test_naive_per_slice_labeling_would_have_overcounted():
    """Sanity check on the test setup itself: confirms the multi-slice
    cell really would be miscounted as 4 instances under 2D-per-slice
    labeling, so this regression test is actually exercising the bug it
    claims to guard against.
    """
    from skimage.measure import label as sk_label

    gt = np.zeros((10, 20, 20), dtype=np.uint8)
    gt[1:5, 5:10, 5:10] = 1

    per_slice_counts = [sk_label(gt[z] > 0).max() for z in range(gt.shape[0])]
    assert sum(per_slice_counts) == 4
