"""segdx command-line interface.

Stage-scoped commands (segdx spec §9): ``check`` is stage 1 (config + IO
validation, ``data_integrity.csv``), ``volumes`` is stage 2 (volume
distribution). Later stages add their own commands here rather than one
big ``run`` command, so each stage's acceptance criteria can be checked
independently -- stage 2 in particular must be inspected before any later
stage runs (spec §9: "這一步做完必須暫停回報，不要直接往下寫").
"""

from __future__ import annotations

from pathlib import Path

import typer

from segdx import plots, report
from segdx.config import ConfigError, load_config
from segdx.io import build_data_integrity_table, discover_samples

app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.command()
def check(config: Path = typer.Option(Path("segdx.toml"), "--config", "-c")) -> None:
    """Stage 1: load+validate segdx.toml, scan the dataset, write data_integrity.csv."""
    try:
        cfg = load_config(config)
    except ConfigError as e:
        typer.secho(str(e), fg=typer.colors.RED)
        raise typer.Exit(1)

    samples = discover_samples(cfg.dataset.base_dir)
    run_dir = report.make_run_dir(cfg, "check")
    integrity = build_data_integrity_table(cfg)
    integrity_path = run_dir / "data_integrity.csv"
    integrity.to_csv(integrity_path, index=False)
    report.write_run_json(run_dir, cfg, samples)

    n_ok = int(integrity["ok"].sum())
    n_total = len(integrity)
    typer.echo(f"samples: {samples}")
    typer.echo(f"data_integrity.csv: {n_ok}/{n_total} 目錄通過檢查 -> {integrity_path}")
    if n_ok != n_total:
        bad = integrity[~integrity["ok"]]
        for _, row in bad.iterrows():
            typer.echo(f"  FAIL sample={row['sample']} role={row['role']}: {row['error']}")
        raise typer.Exit(1)


@app.command()
def volumes(config: Path = typer.Option(Path("segdx.toml"), "--config", "-c")) -> None:
    """Stage 2: label GT/predictions, write volume distribution tables + figures 01-04."""
    cfg = load_config(config)
    samples = discover_samples(cfg.dataset.base_dir)
    run_dir = report.make_run_dir(cfg, "volumes")

    components = report.collect_all_components(cfg, samples)

    dist_table = report.build_volume_distribution_table(components, cfg)
    dist_table.to_csv(run_dir / "tables" / "gt_volume_distribution.csv", index=False)

    sweep_table = report.build_connectivity_sweep_table(cfg, samples)
    sweep_table.to_csv(run_dir / "tables" / "connectivity_sweep.csv", index=False)

    empty_table = report.build_empty_slice_stats_table(cfg, samples)
    empty_table.to_csv(run_dir / "tables" / "empty_slice_stats.csv", index=False)

    gt_volumes = components.loc[components["role"] == "gt", "volume_voxel"].to_numpy()
    pred_volumes = components.loc[components["role"] == "pred", "volume_voxel"].to_numpy()
    min_v, max_v = cfg.size_class.min_volume, cfg.size_class.max_volume
    shared_bins = report.make_volume_bins(components["volume_voxel"].to_numpy())

    fig1 = plots.plot_volume_hist(
        gt_volumes, role="GT", min_volume=min_v, max_volume=max_v, bins=shared_bins
    )
    fig1.savefig(run_dir / "figures" / "01_gt_volume_hist.png", dpi=150)

    fig2 = plots.plot_volume_hist(
        pred_volumes, role="Prediction", min_volume=min_v, max_volume=max_v, bins=shared_bins
    )
    fig2.savefig(run_dir / "figures" / "02_pred_volume_hist.png", dpi=150)

    fig3 = plots.plot_volume_ecdf(
        {"gt": gt_volumes, "pred": pred_volumes}, min_volume=min_v, max_volume=max_v
    )
    fig3.savefig(run_dir / "figures" / "03_volume_ecdf.png", dpi=150)

    fig4 = plots.plot_connectivity_sweep(sweep_table)
    fig4.savefig(run_dir / "figures" / "04_connectivity_sweep.png", dpi=150)

    report.write_run_json(run_dir, cfg, samples)

    typer.echo(f"stage 2 輸出 -> {run_dir}")
    typer.echo("")
    typer.echo(
        f"[stage 2 stop-and-report, segdx spec §9] size_class thresholds: "
        f"min_volume={min_v}, max_volume={max_v}"
    )
    for sample in samples:
        sample_gt = components[(components["sample"] == sample) & (components["role"] == "gt")]
        gt_total = len(sample_gt)
        gt_in_range = int((sample_gt["volume_voxel"] > min_v).sum())
        typer.echo(f"  sample {sample}: gt_count={gt_total} (>{min_v} voxel: {gt_in_range})")
        for model in cfg.models:
            sample_pred = components[
                (components["sample"] == sample)
                & (components["role"] == "pred")
                & (components["model"] == model.name)
            ]
            pred_total = len(sample_pred)
            pred_in_range = int(
                (
                    (sample_pred["volume_voxel"] > min_v) & (sample_pred["volume_voxel"] < max_v)
                ).sum()
            )
            typer.echo(
                f"    model {model.name}: pr_count={pred_total} "
                f"(in_range {min_v}-{max_v}: {pred_in_range})"
            )


def main() -> None:
    app()


if __name__ == "__main__":
    main()
