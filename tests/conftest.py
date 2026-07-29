import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))

from synth import build_synthetic_dataset, write_synthetic_config  # noqa: E402


@pytest.fixture
def synthetic_dataset(tmp_path):
    """A small, deterministic dataset matching segdx spec §1.1's layout
    (2 samples x 8 models), plus a segdx.toml pointing at it. See
    tests/fixtures/synth.py for the exact cell/noise layout.
    """
    root = tmp_path / "dataset"
    info = build_synthetic_dataset(root, samples=["1", "2"])
    config_path = tmp_path / "segdx.toml"
    write_synthetic_config(root, config_path)
    return info, config_path
