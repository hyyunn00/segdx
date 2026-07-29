"""segdx spec §4.2/§10: too_small/too_large components must still show up
in the per-instance table -- segdx annotates size_class, it never deletes
a component the way segdiag/metrics.py's min_size filter does.
"""

from __future__ import annotations

import numpy as np

from segdx.labeling import classify_size, extract_components, label_volume


def test_extract_components_keeps_every_component_regardless_of_size():
    gt = np.zeros((10, 30, 30), dtype=np.uint8)
    gt[0, 0, 0] = 1  # 1 voxel: too_small
    gt[2:4, 5:9, 5:9] = 1  # 2*4*4=32 voxels: in_range
    gt[5:9, 10:18, 10:18] = 1  # 4*8*8=256 voxels: too_large

    labels = label_volume(gt, connectivity=26)
    assert labels.max() == 3  # nothing dropped at the labeling step

    components = extract_components(labels, min_volume=8, max_volume=200)

    # Still 3 rows -- no component removed by size, only annotated.
    assert len(components) == 3
    assert set(components["size_class"]) == {"too_small", "in_range", "too_large"}
    assert set(components["volume_voxel"]) == {1, 32, 256}

    too_small_row = components[components["volume_voxel"] == 1].iloc[0]
    assert too_small_row["size_class"] == "too_small"
    too_large_row = components[components["volume_voxel"] == 256].iloc[0]
    assert too_large_row["size_class"] == "too_large"


def test_classify_size_is_open_interval():
    volumes = np.array([5, 8, 9, 199, 200, 500])
    classes = classify_size(volumes, min_volume=8, max_volume=200)
    # Open interval (segdx spec §4.2, §6): too_small if <= min_volume,
    # too_large if >= max_volume, matching segdiag's `area > min` / `area
    # < max` "keep" convention.
    assert list(classes) == [
        "too_small",  # 5 <= 8
        "too_small",  # 8 <= 8
        "in_range",  # 9
        "in_range",  # 199
        "too_large",  # 200 >= 200
        "too_large",  # 500
    ]
