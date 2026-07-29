"""segdx spec §6/§10: all five fail-fast validations must actually fail
fast -- missing a model entry, duplicate (arch, clahe, dark) combos, and
connectivity=7 must all raise ConfigError before any analysis runs.
"""

from __future__ import annotations

import re

import pytest

from segdx.config import ConfigError, load_config


def test_valid_synthetic_config_loads(synthetic_dataset):
    _info, config_path = synthetic_dataset
    cfg = load_config(config_path)
    assert len(cfg.models) == 8
    assert cfg.topology.connectivity == 26


def test_invalid_connectivity_rejected(synthetic_dataset):
    _info, config_path = synthetic_dataset
    text = config_path.read_text()
    text = text.replace("connectivity = 26", "connectivity = 7")
    config_path.write_text(text)
    with pytest.raises(ConfigError, match="connectivity"):
        load_config(config_path)


def test_missing_model_entry_rejected(synthetic_dataset):
    _info, config_path = synthetic_dataset
    text = config_path.read_text()
    # Drop the last [[models]] block (v12_swin_unetr_clahe_dark).
    idx = text.index('name  = "v12_swin_unetr_clahe_dark"')
    block_start = text.rindex("[[models]]", 0, idx)
    text = text[:block_start] + text[text.index("[output]") :]
    config_path.write_text(text)
    with pytest.raises(ConfigError, match=r"缺少|組合"):
        load_config(config_path)


def test_duplicate_model_combo_rejected(synthetic_dataset):
    _info, config_path = synthetic_dataset
    text = config_path.read_text()
    # Duplicate the first model block's factor combo under a new name.
    dup = (
        '[[models]]\nname  = "v12_unet_baseline_dup"\narch  = "unet"\n'
        "clahe = false\ndark  = false\n"
    )
    text = text.replace("[output]", dup + "[output]")
    config_path.write_text(text)
    with pytest.raises(ConfigError, match="重複"):
        load_config(config_path)


def test_min_volume_must_be_less_than_max_volume(synthetic_dataset):
    _info, config_path = synthetic_dataset
    text = config_path.read_text()
    text = text.replace("min_volume = 8\nmax_volume = 500", "min_volume = 500\nmax_volume = 8")
    config_path.write_text(text)
    with pytest.raises(ConfigError, match="min_volume"):
        load_config(config_path)


def test_missing_pred_folder_rejected(synthetic_dataset):
    info, config_path = synthetic_dataset
    pred_dir = info.root / "1" / "Flatten_561_v12_unet_baseline_mask.scroll-tif"
    for f in pred_dir.iterdir():
        f.unlink()
    pred_dir.rmdir()
    with pytest.raises(ConfigError, match="預測資料夾不存在"):
        load_config(config_path)


def test_missing_input_dir_rejected(synthetic_dataset):
    info, config_path = synthetic_dataset
    dark_dir = info.root / "1" / "Flatten_561_dark"
    for f in dark_dir.iterdir():
        f.unlink()
    dark_dir.rmdir()
    with pytest.raises(ConfigError, match="input_dir 不存在"):
        load_config(config_path)


def test_config_file_not_found(tmp_path):
    with pytest.raises(ConfigError, match=re.escape("config 檔案不存在")):
        load_config(tmp_path / "nope.toml")
