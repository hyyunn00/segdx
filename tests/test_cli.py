"""End-to-end tests for the `segdx check`/`segdx volumes` CLI commands
against the synthetic fixture -- exercises the actual code path a user
runs, not just the underlying functions in isolation.
"""

from __future__ import annotations

from typer.testing import CliRunner

from segdx.cli import app

runner = CliRunner()


def test_check_command_passes_on_synthetic_dataset(synthetic_dataset, tmp_path):
    _info, config_path = synthetic_dataset
    result = runner.invoke(app, ["check", "--config", str(config_path)])
    assert result.exit_code == 0, result.output
    assert "22/22" in result.output


def test_check_command_fails_on_missing_slice(synthetic_dataset):
    info, config_path = synthetic_dataset
    mask_dir = info.root / "1" / "Flatten_561_mask"
    (mask_dir / "z5.tif").unlink()  # a mid-run slice, so this is a real gap

    result = runner.invoke(app, ["check", "--config", str(config_path)])
    assert result.exit_code != 0
    assert "FAIL" in result.output


def test_volumes_command_writes_tables_and_figures(synthetic_dataset):
    _info, config_path = synthetic_dataset
    result = runner.invoke(app, ["volumes", "--config", str(config_path)])
    assert result.exit_code == 0, result.output

    run_dirs = list((config_path.parent / "results").glob("*__volumes"))
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]

    for name in [
        "gt_volume_distribution.csv",
        "connectivity_sweep.csv",
        "empty_slice_stats.csv",
    ]:
        assert (run_dir / "tables" / name).is_file()
    for name in [
        "01_gt_volume_hist.png",
        "02_pred_volume_hist.png",
        "03_volume_ecdf.png",
        "04_connectivity_sweep.png",
    ]:
        assert (run_dir / "figures" / name).is_file()
    assert (run_dir / "run.json").is_file()

    assert "gt_count=5" in result.output
    assert "pr_count=6" in result.output


def test_check_command_rejects_bad_config(tmp_path):
    result = runner.invoke(app, ["check", "--config", str(tmp_path / "missing.toml")])
    assert result.exit_code != 0
