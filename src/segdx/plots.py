"""Figure rendering for segdx reports.

``crop_with_padding`` / ``normalize_for_display`` / ``plot_zcontext_sample``
are ported verbatim from ``segdiag/src/segdiag/checks/_visualization.py``
(source repo: ../segdiag, copied on 2026-07-29) -- the 4x5 Z-context
montage used for manual visual review of a flagged instance (segdx spec
§2.3). Not wired into the CLI yet; segdx stage 2 only needs the volume
distribution figures below, which are new (segdiag has no equivalent).
"""

from __future__ import annotations

from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# Ported from segdiag/src/segdiag/checks/_visualization.py
# -----------------------------------------------------------------------------

_MODALITIES = ["raw", "dark", "gt", "pr"]
_ROW_TITLES = ["Raw Image", "Dark Image", "Ground Truth", "Prediction"]
_COL_TITLES = ["Z - 2", "Z - 1", "Center (Z)", "Z + 1", "Z + 2"]


def crop_with_padding(arr: np.ndarray, bbox, pad: int = 40) -> np.ndarray:
    """Crop ``arr`` to ``bbox`` expanded by ``pad`` pixels of context on each side."""
    min_row, min_col, max_row, max_col = bbox
    h, w = arr.shape
    r_start, r_end = max(0, min_row - pad), min(h, max_row + pad)
    c_start, c_end = max(0, min_col - pad), min(w, max_col + pad)
    return arr[r_start:r_end, c_start:c_end]


def normalize_for_display(arr: np.ndarray) -> np.ndarray:
    """Rescale an intensity image to [0, 1] for matplotlib display."""
    arr_float = arr.astype(np.float32)
    min_v, max_v = arr_float.min(), arr_float.max()
    if max_v - min_v > 1e-6:
        return (arr_float - min_v) / (max_v - min_v)
    return arr_float


def plot_zcontext_sample(
    sample_data: Dict[str, List[np.ndarray]], *, title: str, highlight_row: str
):
    """Render the 4x5 Z-context grid and return the figure.

    ``sample_data`` maps each of ``raw``/``dark``/``gt``/``pr`` to a list of
    5 cropped arrays (Z-2 .. Z+2, center at index 2). ``highlight_row`` picks
    which row gets a red "+" marker on the center column.
    """
    fig, axes = plt.subplots(4, 5, figsize=(20, 16))

    for r, mod in enumerate(_MODALITIES):
        for c in range(5):
            ax = axes[r, c]
            img = sample_data[mod][c]

            if mod in ("gt", "pr"):
                ax.imshow(img > 0, cmap="gray", vmin=0, vmax=1)
            else:
                ax.imshow(normalize_for_display(img), cmap="gray")

            if mod == highlight_row and c == 2:
                h, w = img.shape
                ax.plot([w // 2], [h // 2], "r+", markersize=25, markeredgewidth=3)

            if r == 0:
                ax.set_title(_COL_TITLES[c], fontsize=18, fontweight="bold")
            if c == 0:
                ax.set_ylabel(_ROW_TITLES[r], fontsize=18, fontweight="bold")

            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout()
    plt.suptitle(title, fontsize=22, y=1.02)
    return fig


# -----------------------------------------------------------------------------
# New in segdx: volume distribution figures (stage 2, segdx spec §9)
# -----------------------------------------------------------------------------


def plot_volume_hist(
    volumes: np.ndarray, *, role: str, min_volume: int, max_volume: int, bins=None
):
    """Log-x histogram of component volumes, with min/max_volume marked.

    Backs ``figures/01_gt_volume_hist.png`` and ``figures/02_pred_volume_hist.png``.
    ``bins`` should normally be ``report.make_volume_bins(...)`` -- shared
    across GT/pred/samples/models (segdx spec §7.5: "共用的分箱定義，三個
    工具一致"). If omitted, bins are computed from ``volumes`` alone (only
    correct for a single-series plot).
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    volumes = np.asarray(volumes, dtype=float)
    volumes_positive = volumes[volumes > 0]
    if volumes_positive.size:
        if bins is None:
            from segdx.report import make_volume_bins

            bins = make_volume_bins(volumes_positive)
        ax.hist(volumes_positive, bins=bins, color="#4C72B0", edgecolor="none")
    ax.set_xscale("log")
    ax.axvline(
        min_volume, color="red", linestyle="--", linewidth=1, label=f"min_volume={min_volume}"
    )
    ax.axvline(
        max_volume, color="red", linestyle="--", linewidth=1, label=f"max_volume={max_volume}"
    )
    ax.set_xlabel("volume (voxel, log scale)")
    ax.set_ylabel("count")
    ax.set_title(f"{role} component volume distribution")
    ax.legend()
    plt.tight_layout()
    return fig


def plot_volume_ecdf(volumes_by_role: Dict[str, np.ndarray], *, min_volume: int, max_volume: int):
    """ECDF of component volumes, one line per role, with min/max_volume marked.

    Backs ``figures/03_volume_ecdf.png``.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    for role, volumes in volumes_by_role.items():
        v = np.sort(np.asarray(volumes, dtype=float))
        v = v[v > 0]
        if v.size == 0:
            continue
        y = np.arange(1, v.size + 1) / v.size
        ax.plot(v, y, label=role)
    ax.set_xscale("log")
    ax.axvline(min_volume, color="red", linestyle="--", linewidth=1)
    ax.axvline(max_volume, color="red", linestyle="--", linewidth=1)
    ax.set_xlabel("volume (voxel, log scale)")
    ax.set_ylabel("cumulative fraction")
    ax.set_title("Volume ECDF")
    ax.legend()
    plt.tight_layout()
    return fig


def plot_connectivity_sweep(sweep_df: pd.DataFrame):
    """Bar chart comparing gt_count across connectivity=6/18/26 per sample.

    Backs ``figures/04_connectivity_sweep.png``. ``sweep_df`` has columns
    ``sample, connectivity, gt_count``.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    samples = sorted(sweep_df["sample"].unique())
    connectivities = sorted(sweep_df["connectivity"].unique())
    width = 0.8 / len(connectivities)
    x = np.arange(len(samples))
    for i, conn in enumerate(connectivities):
        sub = sweep_df[sweep_df["connectivity"] == conn].set_index("sample")
        heights = [sub.loc[s, "gt_count"] if s in sub.index else 0 for s in samples]
        ax.bar(x + i * width, heights, width=width, label=f"connectivity={conn}")
    ax.set_xticks(x + width * (len(connectivities) - 1) / 2)
    ax.set_xticklabels(samples)
    ax.set_xlabel("sample")
    ax.set_ylabel("gt_count")
    ax.set_title("Connectivity sweep: gt_count by sample")
    ax.legend()
    plt.tight_layout()
    return fig
