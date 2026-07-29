"""Dataset discovery, natural sort, z-slice integrity checks, and TIFF I/O.

Fixes two traps documented in segdx spec §5 that ``analysis.py`` and
``segdiag`` both have:

- §5.1 lexicographic sort: ``sorted()`` on unpadded z-slice filenames
  (``z1``, ``z10``, ``z2``) silently scrambles z order, which then
  silently scrambles every 3D connected component. This module uses
  natural sort and additionally verifies the parsed z-indices are
  contiguous.
- §5.2 silently-dropped slices: this module fails loud (raises) on any
  missing slice by default, instead of intersecting file sets and
  stacking whatever's left (which fuses non-adjacent z layers).

§5.3 (img_dir fallback) is avoided by construction: callers always derive
input/mask/pred directories directly from ``Config`` (see
``config.py``'s ``sample_input_dir``/``sample_mask_dir``/``sample_pred_dir``),
never by probing the filesystem for "the other non-mask folder".
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import tifffile

TIF_SUFFIXES = (".tif", ".tiff")

#: Matches runs of digits, used both to build a natural-sort key and to
#: extract each filename's z-index (the *last* digit run in the stem,
#: e.g. "Flatten_561_z0007.tif" -> 7, "z1.tif" -> 1).
_DIGIT_RUN = re.compile(r"(\d+)")


def natural_sort_key(name: str) -> Tuple[object, ...]:
    """Split ``name`` into alternating text/int chunks so that, e.g.,
    ``"z2" < "z10"`` (unlike plain lexicographic ``sorted()``, which puts
    "z10" before "z2" -- segdx spec §5.1).
    """
    parts = _DIGIT_RUN.split(name)
    return tuple(int(p) if p.isdigit() else p for p in parts)


def natural_sorted(paths: List[Path]) -> List[Path]:
    return sorted(paths, key=lambda p: natural_sort_key(p.name))


def list_tif_files(directory: Path) -> List[Path]:
    """Return all ``.tif``/``.tiff`` files directly under ``directory``,
    natural-sorted by filename.
    """
    if not directory.is_dir():
        raise FileNotFoundError(f"目錄不存在: {directory}")
    files = [f for f in directory.iterdir() if f.is_file() and f.suffix.lower() in TIF_SUFFIXES]
    return natural_sorted(files)


def extract_z_index(filename: str) -> int:
    """Extract the z-slice index from a filename: the last run of digits
    in the stem. Raises if the filename has no digits at all.
    """
    stem = Path(filename).stem
    matches = _DIGIT_RUN.findall(stem)
    if not matches:
        raise ValueError(f"檔名 '{filename}' 找不到可解析的 z index（沒有數字）")
    return int(matches[-1])


def discover_samples(base_dir: Path) -> List[str]:
    """List sample folder names directly under ``base_dir`` (e.g. "1".."4"),
    natural-sorted. Hidden directories (dotfiles) are excluded.
    """
    base_dir = Path(base_dir)
    if not base_dir.is_dir():
        raise FileNotFoundError(f"base_dir 不存在: {base_dir}")
    dirs = [p for p in base_dir.iterdir() if p.is_dir() and not p.name.startswith(".")]
    return [p.name for p in natural_sorted(dirs)]


@dataclass(frozen=True)
class ZContinuity:
    """Result of checking whether a directory's parsed z-indices form a
    contiguous run (no gaps) in natural-sort file order.
    """

    z_indices: Tuple[int, ...]
    is_continuous: bool
    gaps: Tuple[int, ...]  # missing integers within [min(z_indices), max(z_indices)]
    is_sorted: bool  # z_indices strictly increasing in natural-sort file order

    @property
    def n_slices(self) -> int:
        return len(self.z_indices)

    @property
    def z_start(self) -> Optional[int]:
        return self.z_indices[0] if self.z_indices else None

    @property
    def z_end(self) -> Optional[int]:
        return self.z_indices[-1] if self.z_indices else None


def check_z_continuity(files: List[Path]) -> ZContinuity:
    """Parse z-indices from ``files`` (assumed already natural-sorted) and
    check they strictly increase with no gaps.
    """
    z_indices = tuple(extract_z_index(f.name) for f in files)
    is_sorted = all(z_indices[i] < z_indices[i + 1] for i in range(len(z_indices) - 1))
    if z_indices:
        full_range = set(range(z_indices[0], z_indices[-1] + 1))
        gaps = tuple(sorted(full_range - set(z_indices)))
    else:
        gaps = ()
    is_continuous = is_sorted and not gaps
    return ZContinuity(
        z_indices=z_indices, is_continuous=is_continuous, gaps=gaps, is_sorted=is_sorted
    )


def read_tif(path: Path) -> np.ndarray:
    return tifffile.imread(str(path))


def load_volume(directory: Path, *, fail_on_gap: bool = True) -> Tuple[np.ndarray, ZContinuity]:
    """Natural-sort and stack every TIFF slice in ``directory`` into a 3D
    ``(Z, Y, X)`` array.

    Fails loud (raises ``ValueError``) if the z-indices have gaps or are
    out of order, unless ``fail_on_gap=False`` -- segdx spec §5.2. There
    is deliberately no "tolerate and fill with empty layers" path here;
    that's a caller-level decision (see ``load_paired_volumes``) because
    filling requires knowing what the *other* volume's z-index set looks
    like to reconstruct correct geometry.
    """
    files = list_tif_files(directory)
    if not files:
        raise ValueError(f"目錄底下沒有任何 tif 檔案: {directory}")
    continuity = check_z_continuity(files)
    if fail_on_gap and not continuity.is_continuous:
        raise ValueError(
            f"{directory}: z index 不連續或未遞增 "
            f"(z_indices={continuity.z_indices}, gaps={continuity.gaps})"
        )
    slices = [read_tif(f) for f in files]
    shapes = {s.shape for s in slices}
    if len(shapes) > 1:
        raise ValueError(f"{directory}: slice shape 不一致: {shapes}")
    vol = np.stack(slices, axis=0)
    assert vol.ndim == 3
    return vol, continuity


@dataclass(frozen=True)
class DirIntegrity:
    """One row of ``data_integrity.csv``: what a single directory scan
    found, without raising -- diagnostic data belongs in a table, not just
    a log line (segdx spec §5.2).
    """

    sample: str
    role: str  # "input" | "mask" | "pred:{model_name}"
    directory: str
    exists: bool
    n_files: int
    z_start: Optional[int]
    z_end: Optional[int]
    z_continuous: bool
    z_gaps: str  # comma-joined ints, "" if none
    shape: str  # "HxW", "" if unreadable/inconsistent
    shape_consistent: bool
    ok: bool
    error: str


def scan_directory_integrity(sample: str, role: str, directory: Path) -> DirIntegrity:
    """Scan one directory (input/mask/pred) and report its integrity
    without raising -- used to build ``data_integrity.csv``.
    """
    if not directory.is_dir():
        return DirIntegrity(
            sample=sample,
            role=role,
            directory=str(directory),
            exists=False,
            n_files=0,
            z_start=None,
            z_end=None,
            z_continuous=False,
            z_gaps="",
            shape="",
            shape_consistent=False,
            ok=False,
            error="目錄不存在",
        )

    try:
        files = list_tif_files(directory)
    except Exception as e:
        return DirIntegrity(
            sample=sample,
            role=role,
            directory=str(directory),
            exists=True,
            n_files=0,
            z_start=None,
            z_end=None,
            z_continuous=False,
            z_gaps="",
            shape="",
            shape_consistent=False,
            ok=False,
            error=str(e),
        )

    if not files:
        return DirIntegrity(
            sample=sample,
            role=role,
            directory=str(directory),
            exists=True,
            n_files=0,
            z_start=None,
            z_end=None,
            z_continuous=False,
            z_gaps="",
            shape="",
            shape_consistent=False,
            ok=False,
            error="目錄底下沒有任何 tif 檔案",
        )

    error = ""
    try:
        continuity = check_z_continuity(files)
    except Exception as e:
        return DirIntegrity(
            sample=sample,
            role=role,
            directory=str(directory),
            exists=True,
            n_files=len(files),
            z_start=None,
            z_end=None,
            z_continuous=False,
            z_gaps="",
            shape="",
            shape_consistent=False,
            ok=False,
            error=f"z index 解析失敗: {e}",
        )

    shapes = set()
    try:
        for f in files:
            shapes.add(read_tif(f).shape[-2:])
    except Exception as e:
        error = f"讀取 tif 失敗: {e}"

    shape_consistent = len(shapes) == 1
    shape_str = ""
    if shape_consistent:
        h, w = next(iter(shapes))
        shape_str = f"{h}x{w}"

    ok = continuity.is_continuous and shape_consistent and not error

    return DirIntegrity(
        sample=sample,
        role=role,
        directory=str(directory),
        exists=True,
        n_files=len(files),
        z_start=continuity.z_start,
        z_end=continuity.z_end,
        z_continuous=continuity.is_continuous,
        z_gaps=",".join(str(g) for g in continuity.gaps),
        shape=shape_str,
        shape_consistent=shape_consistent,
        ok=ok,
        error=error,
    )


def build_data_integrity_table(config) -> pd.DataFrame:
    """Scan every (sample, role) directory the config references --
    input, mask, and one prediction folder per model -- and return the
    ``data_integrity.csv`` table (segdx spec §5.2, §9 stage-1 acceptance
    criterion).
    """
    rows: List[DirIntegrity] = []
    samples = discover_samples(config.dataset.base_dir)
    for sample in samples:
        rows.append(scan_directory_integrity(sample, "mask", config.sample_mask_dir(sample)))
        seen_input_dirs = set()
        for model in config.models:
            input_dir = config.sample_input_dir(sample, model)
            if input_dir not in seen_input_dirs:
                seen_input_dirs.add(input_dir)
                role = "input_dark" if model.dark else "input_raw"
                rows.append(scan_directory_integrity(sample, role, input_dir))
            rows.append(
                scan_directory_integrity(
                    sample, f"pred:{model.name}", config.sample_pred_dir(sample, model)
                )
            )
    return pd.DataFrame([r.__dict__ for r in rows])
