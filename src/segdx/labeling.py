"""3D connected-component labeling and cc3d<->skimage connectivity mapping.

Ported from ``segdiag/src/segdiag/core/matching.py`` (source repo:
../segdiag, copied on 2026-07-29): only the ``CC3D_TO_SKIMAGE_CONNECTIVITY_3D``
table and ``cc3d_to_skimage_connectivity()`` are migrated verbatim (segdx
spec §2.3). Everything else in this module -- ``label_volume`` and the
``size_class`` annotation -- is new: segdx labels and *annotates* size
class without ever deleting a component (segdx spec §4.2), unlike
segdiag's ``filter_labels_by_volume`` which zeroes components out.
"""

from __future__ import annotations

from typing import Dict, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from skimage.measure import label as sk_label
from skimage.measure import regionprops

#: cc3d (MARS's 3Dfilter package) expresses 3D connectivity as a neighbor
#: count (6/18/26); skimage.measure.label uses 1..ndim. Both name the same
#: three physical connectivity levels -- this is the single place that
#: translates between them; downstream code must use the cc3d convention
#: (6/18/26) everywhere else so the two numbering systems never get mixed
#: without an error.
CC3D_TO_SKIMAGE_CONNECTIVITY_3D: Dict[int, int] = {6: 1, 18: 2, 26: 3}

SizeClass = Literal["too_small", "in_range", "too_large"]


def cc3d_to_skimage_connectivity(cc3d_connectivity: int) -> int:
    """Convert a cc3d-style 3D connectivity (6/18/26, the MARS ``3Dfilter``
    convention) to the 1/2/3 that ``skimage.measure.label`` expects.

    Unlike segdiag's version, ``None`` is not accepted here: segdx spec
    §4.7 requires ``connectivity`` to be explicitly one of 6/18/26 at the
    diagnostic layer (skimage's ``None`` default means different things in
    2D vs. 3D, which is a bug trap). The parity layer passes ``None``
    straight through to ``vendor/metrics.py`` instead of going through
    this function -- see ``parity.py``.
    """
    try:
        return CC3D_TO_SKIMAGE_CONNECTIVITY_3D[cc3d_connectivity]
    except KeyError:
        raise ValueError(
            f"connectivity 必須是 {sorted(CC3D_TO_SKIMAGE_CONNECTIVITY_3D)} "
            f"其中之一（cc3d/MARS 慣例），收到 {cc3d_connectivity!r}"
        )


def label_volume(vol: np.ndarray, connectivity: int) -> np.ndarray:
    """Label 3D connected components in ``vol`` (binarized as ``vol > 0``).

    ``connectivity`` uses the cc3d convention (6/18/26); see
    :func:`cc3d_to_skimage_connectivity`. Requires a 3D array -- callers
    are responsible for stacking z-slices first (see ``io.py``).
    """
    if vol.ndim != 3:
        raise ValueError(f"label_volume expects a 3D array, got ndim={vol.ndim}")
    skimage_connectivity = cc3d_to_skimage_connectivity(connectivity)
    return sk_label(vol > 0, connectivity=skimage_connectivity)


def classify_size(volume_voxel: np.ndarray, min_volume: int, max_volume: int) -> np.ndarray:
    """Annotate each component's voxel volume with a ``size_class``.

    Open interval, matching segdiag's MARS-alignment convention (segdx
    spec §4.2, §6): ``too_small`` if ``volume_voxel <= min_volume``,
    ``too_large`` if ``volume_voxel >= max_volume``, else ``in_range``.
    Deliberately just a label -- callers must keep every component instead
    of dropping ``too_small``/``too_large`` ones (segdx spec §4.2's central
    design decision: annotate, don't delete).
    """
    out = np.full(volume_voxel.shape, "in_range", dtype=object)
    out[volume_voxel <= min_volume] = "too_small"
    out[volume_voxel >= max_volume] = "too_large"
    return out


def extract_components(
    labels: np.ndarray,
    *,
    voxel_size: Optional[Tuple[float, float, float]] = None,
    min_volume: Optional[int] = None,
    max_volume: Optional[int] = None,
) -> pd.DataFrame:
    """Build a per-component table from an already-labeled 3D array: one
    row per connected component, with its own voxel volume, centroid,
    bounding box, and (if ``min_volume``/``max_volume`` given) its
    ``size_class`` -- the shared building block behind ``instances.parquet``
    (segdx spec §7.1) and the stage-2 volume distribution outputs.

    Never drops a component (segdx spec §4.2); every label in ``labels``
    becomes exactly one row.
    """
    props = regionprops(labels)
    rows = []
    z, y, x = voxel_size if voxel_size is not None else (1.0, 1.0, 1.0)
    voxel_volume_um3 = z * y * x
    for prop in props:
        volume_voxel = int(prop.area)
        bbox_min_z, bbox_min_y, bbox_min_x, bbox_max_z, bbox_max_y, bbox_max_x = prop.bbox
        rows.append(
            {
                "instance_id": int(prop.label),
                "volume_voxel": volume_voxel,
                "volume_um3": volume_voxel * voxel_volume_um3,
                "centroid_z": float(prop.centroid[0]),
                "centroid_y": float(prop.centroid[1]),
                "centroid_x": float(prop.centroid[2]),
                "bbox_min_z": int(bbox_min_z),
                "bbox_min_y": int(bbox_min_y),
                "bbox_min_x": int(bbox_min_x),
                "bbox_max_z": int(bbox_max_z),
                "bbox_max_y": int(bbox_max_y),
                "bbox_max_x": int(bbox_max_x),
            }
        )
    df = pd.DataFrame(
        rows,
        columns=[
            "instance_id",
            "volume_voxel",
            "volume_um3",
            "centroid_z",
            "centroid_y",
            "centroid_x",
            "bbox_min_z",
            "bbox_min_y",
            "bbox_min_x",
            "bbox_max_z",
            "bbox_max_y",
            "bbox_max_x",
        ],
    )
    if not df.empty:
        z_dim, y_dim, x_dim = labels.shape
        df["touches_border"] = (
            (df["bbox_min_z"] == 0)
            | (df["bbox_min_y"] == 0)
            | (df["bbox_min_x"] == 0)
            | (df["bbox_max_z"] == z_dim)
            | (df["bbox_max_y"] == y_dim)
            | (df["bbox_max_x"] == x_dim)
        )
    else:
        df["touches_border"] = pd.Series(dtype=bool)

    if min_volume is not None and max_volume is not None:
        df["size_class"] = classify_size(df["volume_voxel"].to_numpy(), min_volume, max_volume)
    return df
