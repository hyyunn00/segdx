"""Per-slice raw-image-quality metrics.

``compute_image_quality_metrics`` is ported verbatim from
``segdiag/src/segdiag/checks/raw_image_quality.py`` (source repo:
../segdiag, copied on 2026-07-29). Used by segdx spec §4.8's covariate
analysis: baseline image quality (SNR, Laplacian variance) is a
sample-level covariate shared by all eight models, plotted against each
sample's paired preprocessing effect.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import laplace
from skimage.measure import label as sk_label
from skimage.measure import regionprops


def compute_image_quality_metrics(gt_arr: np.ndarray, raw_arr: np.ndarray) -> dict:
    """Compute per-slice raw-image-quality metrics.

    - ``snr_estimate``: foreground (GT-covered) mean intensity over
      background (outside GT) standard deviation - a simple, annotation-
      informed signal-to-noise proxy.
    - ``laplacian_variance``: variance of the Laplacian of the raw image;
      lower means blurrier.
    - ``saturation_pct``: percentage of pixels sitting at the image's own
      max value (saturated/clipped).
    - ``gt_instance_count`` / ``gt_touching_border_pct``: how many GT
      instances are on this slice, and what fraction touch the image
      border (and are therefore possibly truncated annotations).
    """
    raw_float = raw_arr.astype(np.float64)
    fg_mask = gt_arr > 0
    bg_mask = ~fg_mask

    fg_mean = float(raw_float[fg_mask].mean()) if fg_mask.any() else float("nan")
    bg_std = float(raw_float[bg_mask].std()) if bg_mask.any() else float("nan")
    if bg_mask.any() and bg_std > 1e-9 and not np.isnan(fg_mean):
        snr_estimate = float(fg_mean / bg_std)
    else:
        snr_estimate = 0.0

    max_val = raw_float.max()
    saturation_pct = float((raw_float == max_val).mean() * 100.0)
    laplacian_variance = float(laplace(raw_float).var())

    # Deliberately not fed the diagnostic-layer connectivity parameter:
    # this is a single 2D slice cross-section count, and the cc3d/MARS
    # 18-connectivity is a purely 3D concept that doesn't apply in 2D.
    gt_labels = sk_label(gt_arr > 0, connectivity=None)
    props = regionprops(gt_labels)
    gt_instance_count = len(props)
    if gt_instance_count:
        h, w = gt_arr.shape
        touching = sum(
            1 for p in props if p.bbox[0] == 0 or p.bbox[1] == 0 or p.bbox[2] == h or p.bbox[3] == w
        )
        gt_touching_border_pct = float(touching / gt_instance_count * 100.0)
    else:
        gt_touching_border_pct = 0.0

    return {
        "mean_intensity": float(raw_float.mean()),
        "std_intensity": float(raw_float.std()),
        "snr_estimate": snr_estimate,
        "saturation_pct": saturation_pct,
        "laplacian_variance": laplacian_variance,
        "gt_instance_count": gt_instance_count,
        "gt_touching_border_pct": gt_touching_border_pct,
    }
