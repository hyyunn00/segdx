"""Builds a small synthetic dataset matching segdx spec §1.1's directory
layout, for tests and local smoke runs (the real dataset isn't available
on this development machine). Deterministic -- no randomness -- so tests
are reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import tifffile

RAW_NAME = "Flatten_561"
MASK_NAME = "Flatten_561_mask"

#: The 2x2x2 factorial model list (segdx spec §6).
MODEL_SPECS: List[Tuple[str, str, bool, bool]] = [
    ("v12_unet_baseline", "unet", False, False),
    ("v12_unet_clahe", "unet", True, False),
    ("v12_unet_dark", "unet", False, True),
    ("v12_unet_clahe_dark", "unet", True, True),
    ("v12_swin_unetr_baseline", "swin_unetr", False, False),
    ("v12_swin_unetr_clahe", "swin_unetr", True, False),
    ("v12_swin_unetr_dark", "swin_unetr", False, True),
    ("v12_swin_unetr_clahe_dark", "swin_unetr", True, True),
]

#: GT cell boxes shared by every sample: (z_slice, y_slice, x_slice).
#: Sizes chosen so each size_class shows up under the synthetic config's
#: min_volume=8 / max_volume=500 (see tests/fixtures/segdx.synthetic.toml):
#: "tiny" (3 vox) < min_volume, "big" (600 vox) > max_volume, rest in range.
GT_CELLS: Dict[str, Tuple[slice, slice, slice]] = {
    "a": (slice(1, 4), slice(5, 10), slice(5, 10)),  # 3*5*5=75, spans 3 z-slices
    "b": (slice(2, 6), slice(20, 25), slice(20, 26)),  # 4*5*6=120, spans 4 z-slices
    "c": (slice(7, 9), slice(30, 33), slice(6, 9)),  # 2*3*3=18
    "tiny": (slice(9, 10), slice(2, 3), slice(2, 5)),  # 1*1*3=3 voxels, too_small
    "big": (slice(1, 11), slice(35, 41), slice(30, 40)),  # 10*6*10=600 voxels, too_large
}

N_SLICES = 12
H = 48
W = 48


@dataclass(frozen=True)
class SyntheticDatasetInfo:
    root: Path
    samples: List[str]
    n_slices: int
    h: int
    w: int
    gt_cells: Dict[str, Tuple[slice, slice, slice]]


def _empty_volume() -> np.ndarray:
    return np.zeros((N_SLICES, H, W), dtype=np.uint8)


def _write_stack(directory: Path, vol: np.ndarray) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for z in range(vol.shape[0]):
        # Deliberately unpadded filenames (z0.tif .. z11.tif) so tests
        # exercise the natural-sort fix (segdx spec §5.1) instead of
        # accidentally sidestepping it with zero-padded names.
        tifffile.imwrite(directory / f"z{z}.tif", vol[z])


def _make_gt_volume() -> np.ndarray:
    vol = _empty_volume()
    for box in GT_CELLS.values():
        vol[box] = 1
    return vol


def _make_pred_volume(sample_idx: int, model_idx: int) -> np.ndarray:
    """GT plus a few deterministic perturbations so predictions aren't
    identical to GT or to each other: drops the "c" cell (a miss), adds
    two 1-voxel noise specks, and shifts "b" slightly for some
    (sample, model) combinations (a near-but-not-exact match).
    """
    vol = _empty_volume()
    for name, box in GT_CELLS.items():
        if name == "c":
            continue  # simulate a missed detection
        vol[box] = 1

    # A couple of tiny noise specks, position perturbed by model/sample
    # index so different (sample, model) combinations aren't identical.
    noise_z = 5 + (model_idx % 3)
    noise_y = 40 + (sample_idx % 4)
    noise_x = 2 + (model_idx % 5)
    vol[noise_z, noise_y, noise_x] = 1
    vol[noise_z, min(noise_y + 2, H - 1), min(noise_x + 3, W - 1)] = 1

    return vol


def build_synthetic_dataset(root: Path, samples: List[str] = ("1", "2")) -> SyntheticDatasetInfo:
    """Populate ``root`` with the full segdx spec §1.1 directory layout
    for the given sample names.
    """
    root = Path(root)
    gt_vol = _make_gt_volume()
    dark_scale = 0.5

    for s_idx, sample in enumerate(samples):
        sample_dir = root / sample

        rng_base = (np.indices((N_SLICES, H, W)).sum(axis=0) * 7 + s_idx) % 256
        raw_vol = rng_base.astype(np.uint16) * 40
        dark_vol = (raw_vol.astype(np.float32) * dark_scale).astype(np.uint16)

        _write_stack(sample_dir / RAW_NAME, raw_vol)
        _write_stack(sample_dir / f"{RAW_NAME}_dark", dark_vol)
        _write_stack(sample_dir / MASK_NAME, gt_vol)

        for m_idx, (name, _arch, _clahe, _dark) in enumerate(MODEL_SPECS):
            pred_vol = _make_pred_volume(s_idx, m_idx)
            pred_dir = sample_dir / f"{RAW_NAME}_{name}_mask.scroll-tif"
            _write_stack(pred_dir, pred_vol)

    return SyntheticDatasetInfo(
        root=root, samples=list(samples), n_slices=N_SLICES, h=H, w=W, gt_cells=GT_CELLS
    )


def write_synthetic_config(root: Path, config_path: Path) -> None:
    """Write a segdx.toml pointing at ``root``, using thresholds scaled to
    the synthetic dataset's tiny cell sizes (min_volume=8, max_volume=500)
    rather than the real-data defaults (40/10000) -- see GT_CELLS' docstring.
    """
    models_toml = "\n".join(
        f'[[models]]\nname  = "{name}"\narch  = "{arch}"\nclahe = {str(clahe).lower()}\ndark  = {str(dark).lower()}\n'
        for name, arch, clahe, dark in MODEL_SPECS
    )
    text = f"""[dataset]
base_dir   = "{root.as_posix()}"
raw_name   = "{RAW_NAME}"
mask_name  = "{MASK_NAME}"
voxel_size = [2.0, 0.3, 0.3]

[topology]
connectivity = 26
tau          = [0.0, 0.1, 0.5]
edge_metric  = "gt_coverage"

[size_class]
min_volume = 8
max_volume = 500

[parity]
min_iou      = 0.5
min_size     = 0
hd_percentile = 95.0

{models_toml}
[output]
results_dir = "{(config_path.parent / 'results').as_posix()}"
cache_dir   = "{(config_path.parent / '.cache' / 'segdx').as_posix()}"
"""
    config_path.write_text(text, encoding="utf-8")
