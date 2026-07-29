"""Tests for report.py's stage-2 table builders, including a regression
test for a float-rounding bug caught during manual smoke testing: values
sitting exactly at the maximum were silently dropped from the volume
histogram because ``10 ** log10(x) != x`` in floating point.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from segdx.config import load_config
from segdx.io import build_data_integrity_table
from segdx.report import build_volume_distribution_table, collect_all_components, make_volume_bins


def test_make_volume_bins_never_drops_the_max_value():
    # 600.0 is exactly the kind of value that np.logspace(log10(lo),
    # log10(hi), n) can round-trip to just below `hi`, silently excluding
    # it from np.histogram's last bin.
    volumes = np.array([3.0, 18.0, 75.0, 120.0, 600.0])
    bins = make_volume_bins(volumes, n_bins=30)
    counts, _ = np.histogram(volumes, bins=bins)
    assert counts.sum() == len(volumes)
    assert bins[0] == volumes.min()
    assert bins[-1] == volumes.max()


def test_build_volume_distribution_table_conserves_instance_count(synthetic_dataset):
    info, config_path = synthetic_dataset
    cfg = load_config(config_path)
    components = collect_all_components(cfg, info.samples)
    dist = build_volume_distribution_table(components, cfg)

    for (sample, role, model), group in components.groupby(
        ["sample", "role", "model"], dropna=False
    ):
        expected = len(group)
        model_mask = dist["model"].isna() if pd.isna(model) else dist["model"] == model
        mask = (dist["sample"] == sample) & (dist["role"] == role) & model_mask
        actual = dist.loc[mask, "n_instances"].sum()
        assert actual == expected, f"{sample}/{role}/{model}: binned {actual} != actual {expected}"


def test_data_integrity_table_passes_on_synthetic_dataset(synthetic_dataset):
    info, config_path = synthetic_dataset
    cfg = load_config(config_path)
    table = build_data_integrity_table(cfg)
    assert not table.empty
    assert table["ok"].all(), table[~table["ok"]]
    # 2 samples * (1 mask + 1 raw-or-dark input dir per unique dark value + 8 pred) = 2 * (1+2+8) = 22
    assert len(table) == 2 * (1 + 2 + 8)


def test_data_integrity_flags_missing_slice(synthetic_dataset):
    info, config_path = synthetic_dataset
    cfg = load_config(config_path)
    mask_dir = info.root / "1" / "Flatten_561_mask"
    victim = sorted(mask_dir.glob("*.tif"))[4]
    victim.unlink()

    table = build_data_integrity_table(cfg)
    row = table[(table["sample"] == "1") & (table["role"] == "mask")].iloc[0]
    assert not row["ok"]
    assert not row["z_continuous"]
