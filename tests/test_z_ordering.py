"""segdx spec §10: natural sort must order z1/z2/z10 correctly, and
missing slices must raise (fail loud), not get silently dropped (§5.1, §5.2).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

from segdx.io import (
    check_z_continuity,
    discover_samples,
    list_tif_files,
    load_volume,
    natural_sorted,
)


def _touch_tifs(directory: Path, names: list[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        tifffile.imwrite(directory / name, np.zeros((4, 4), dtype=np.uint8))


def test_natural_sort_orders_unpadded_z_indices():
    names = ["z1.tif", "z10.tif", "z2.tif", "z20.tif", "z3.tif"]
    paths = [Path(n) for n in names]
    sorted_paths = natural_sorted(paths)
    assert [p.name for p in sorted_paths] == ["z1.tif", "z2.tif", "z3.tif", "z10.tif", "z20.tif"]


def test_list_tif_files_natural_sorted(tmp_path):
    names = [f"z{i}.tif" for i in (1, 10, 2, 20, 3)]
    _touch_tifs(tmp_path, names)
    files = list_tif_files(tmp_path)
    assert [f.name for f in files] == ["z1.tif", "z2.tif", "z3.tif", "z10.tif", "z20.tif"]


def test_check_z_continuity_detects_gap(tmp_path):
    names = [f"z{i}.tif" for i in (0, 1, 2, 3, 5, 6)]  # missing z4
    _touch_tifs(tmp_path, names)
    files = list_tif_files(tmp_path)
    result = check_z_continuity(files)
    assert not result.is_continuous
    assert result.gaps == (4,)


def test_check_z_continuity_passes_for_contiguous_run(tmp_path):
    names = [f"z{i}.tif" for i in range(12)]
    _touch_tifs(tmp_path, names)
    files = list_tif_files(tmp_path)
    result = check_z_continuity(files)
    assert result.is_continuous
    assert result.gaps == ()
    assert result.n_slices == 12


def test_load_volume_fails_loud_on_missing_slice(tmp_path):
    names = [f"z{i}.tif" for i in (0, 1, 2, 3, 5)]  # missing z4
    _touch_tifs(tmp_path, names)
    with pytest.raises(ValueError, match="不連續"):
        load_volume(tmp_path)


def test_load_volume_stacks_in_correct_z_order(tmp_path):
    # z0 all zeros, z1 all ones, ..., z9 all nines -- if natural sort were
    # broken (lexicographic z1 < z10... but here single digits only up to
    # 9, so use double-digit to actually trigger the bug) z-order would
    # scramble the values.
    tmp_path.mkdir(exist_ok=True)
    values = list(range(11))  # z0..z10, exercises "z10" vs "z2" ordering
    for i in values:
        tifffile.imwrite(tmp_path / f"z{i}.tif", np.full((4, 4), i, dtype=np.uint8))
    vol, continuity = load_volume(tmp_path)
    assert continuity.is_continuous
    assert list(vol[:, 0, 0]) == values


def test_discover_samples_natural_sorted(tmp_path):
    for name in ["10", "2", "1", "3"]:
        (tmp_path / name).mkdir()
    assert discover_samples(tmp_path) == ["1", "2", "3", "10"]
