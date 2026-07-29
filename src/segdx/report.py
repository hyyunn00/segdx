"""Run-directory setup, caching, and table assembly for segdx outputs.

Stage 2 (volume distribution) lives here for now; later stages add their
own table builders to this module rather than growing a parallel
"stage2.py"/"stage4.py" split (segdx spec §7 fixes the module list and
has no such files).
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from segdx import __version__
from segdx.config import Config
from segdx.io import discover_samples, list_tif_files, load_volume
from segdx.labeling import extract_components, label_volume

# -----------------------------------------------------------------------------
# Run directory + run.json (segdx spec §8)
# -----------------------------------------------------------------------------


def make_run_dir(config: Config, tag: str) -> Path:
    """Create ``results/<timestamp>__<tag>/{tables,figures}/`` (segdx spec
    §8). Each run gets its own directory -- flat ``{tag}__`` filename
    prefixes (segdiag's convention, segdx spec §8 rule 2) are replaced by
    the run_id directory name itself.
    """
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_dir = config.output.results_dir / f"{ts}__{tag}"
    (run_dir / "tables").mkdir(parents=True, exist_ok=True)
    (run_dir / "figures").mkdir(parents=True, exist_ok=True)
    return run_dir


def _hash_directory_files(directory: Path, h: "hashlib._Hash") -> None:
    for f in list_tif_files(directory):
        st = f.stat()
        h.update(str(f).encode())
        h.update(str(st.st_mtime_ns).encode())
        h.update(str(st.st_size).encode())


def compute_input_files_hash(config: Config, samples: List[str]) -> str:
    """Hash every input TIFF's path + mtime + size across all
    sample/model directories the run touches -- recorded in ``run.json``
    so any figure can be traced back to exactly which input files
    produced it (segdx spec §8 rule 5).
    """
    h = hashlib.sha256()
    seen: set = set()
    for sample in sorted(samples):
        dirs = [config.sample_mask_dir(sample)]
        for model in config.models:
            dirs.append(config.sample_input_dir(sample, model))
            dirs.append(config.sample_pred_dir(sample, model))
        for d in dirs:
            if d in seen or not d.is_dir():
                continue
            seen.add(d)
            _hash_directory_files(d, h)
    return h.hexdigest()


def write_run_json(run_dir: Path, config: Config, samples: List[str]) -> Path:
    payload = {
        "timestamp": datetime.now().isoformat(),
        "segdx_version": __version__,
        "config_path": str(config.config_path),
        "config_toml": config.raw_text,
        "samples": samples,
        "input_files_sha256": compute_input_files_hash(config, samples),
    }
    path = run_dir / "run.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


# -----------------------------------------------------------------------------
# Cache (segdx spec §5.6): keyed on file list + mtime + params, lives
# under config.output.cache_dir, never under results/.
# -----------------------------------------------------------------------------


def _components_cache_key(
    files: List[Path], connectivity: int, min_volume: int, max_volume: int, voxel_size: Tuple
) -> str:
    h = hashlib.sha256()
    for f in files:
        st = f.stat()
        h.update(str(f).encode())
        h.update(str(st.st_mtime_ns).encode())
        h.update(str(st.st_size).encode())
    h.update(repr((connectivity, min_volume, max_volume, voxel_size)).encode())
    return h.hexdigest()[:32]


def load_components_cached(directory: Path, config: Config) -> pd.DataFrame:
    """Label ``directory``'s stacked volume and extract its component
    table, transparently cached under ``config.output.cache_dir``. Cache
    key includes the parameter triple (connectivity, min_volume,
    max_volume) plus voxel_size, so changing any of them invalidates the
    cache automatically -- no ``--refresh-cache`` flag to forget (segdx
    spec §5.6).
    """
    files = list_tif_files(directory)
    key = _components_cache_key(
        files,
        config.topology.connectivity,
        config.size_class.min_volume,
        config.size_class.max_volume,
        config.dataset.voxel_size,
    )
    cache_dir = config.output.cache_dir
    cache_path = cache_dir / f"{key}.instances.parquet"
    if cache_path.is_file():
        return pd.read_parquet(cache_path)

    vol, _ = load_volume(directory)
    labels = label_volume(vol, config.topology.connectivity)
    df = extract_components(
        labels,
        voxel_size=config.dataset.voxel_size,
        min_volume=config.size_class.min_volume,
        max_volume=config.size_class.max_volume,
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path)
    return df


# -----------------------------------------------------------------------------
# Stage 2: volume distribution (segdx spec §9 stage 2, §7.5)
# -----------------------------------------------------------------------------


def collect_all_components(config: Config, samples: Optional[List[str]] = None) -> pd.DataFrame:
    """Label GT and every model's prediction for every sample at the
    config's declared connectivity; one row per component, tagged with
    sample/role/model (segdx spec §4.2's shared building block, reused by
    every later stage).
    """
    samples = samples if samples is not None else discover_samples(config.dataset.base_dir)
    frames = []
    for sample in samples:
        gt_df = load_components_cached(config.sample_mask_dir(sample), config)
        gt_df = gt_df.copy()
        gt_df["sample"] = sample
        gt_df["role"] = "gt"
        gt_df["model"] = None
        frames.append(gt_df)

        for model in config.models:
            pred_df = load_components_cached(config.sample_pred_dir(sample, model), config)
            pred_df = pred_df.copy()
            pred_df["sample"] = sample
            pred_df["role"] = "pred"
            pred_df["model"] = model.name
            frames.append(pred_df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def make_volume_bins(volumes: np.ndarray, n_bins: int = 30) -> np.ndarray:
    """Shared log-spaced bin edges over every positive volume in
    ``volumes`` -- segdx spec §7.5: "共用的分箱定義，三個工具一致".
    """
    positive = volumes[volumes > 0]
    if positive.size == 0:
        return np.array([0.0, 1.0])
    lo, hi = positive.min(), positive.max()
    if lo == hi:
        lo = max(lo * 0.5, 1e-9)
        hi = hi * 2
    edges = np.logspace(np.log10(lo), np.log10(hi), n_bins + 1)
    # log10/logspace round-tripping can land the last edge a hair below
    # `hi` (e.g. 599.9999999999997 for hi=600.0), which makes
    # np.histogram silently drop any value exactly at the maximum. Snap
    # the outer edges to the true min/max so nothing at the boundary is
    # ever lost.
    edges[0] = lo
    edges[-1] = hi
    return edges


def build_volume_distribution_table(components: pd.DataFrame, config: Config) -> pd.DataFrame:
    """``gt_volume_distribution.csv`` (segdx spec §7.5): one row per
    (sample, role, model, volume_bin).
    """
    if components.empty:
        return pd.DataFrame(
            columns=[
                "sample",
                "role",
                "model",
                "volume_bin",
                "n_instances",
                "n_instances_cumulative",
                "pct_of_total_volume",
                "n_below_min_volume",
                "n_above_max_volume",
            ]
        )

    bins = make_volume_bins(components["volume_voxel"].to_numpy())
    min_volume = config.size_class.min_volume
    max_volume = config.size_class.max_volume

    rows = []
    for (sample, role, model), group in components.groupby(
        ["sample", "role", "model"], dropna=False
    ):
        volumes = group["volume_voxel"].to_numpy(dtype=float)
        total_volume = volumes.sum()
        counts, edges = np.histogram(volumes, bins=bins)
        bin_volume_sum, _ = np.histogram(volumes, bins=bins, weights=volumes)
        n_below_min = int((volumes <= min_volume).sum())
        n_above_max = int((volumes >= max_volume).sum())
        cumulative = 0
        for i in range(len(counts)):
            cumulative += int(counts[i])
            rows.append(
                {
                    "sample": sample,
                    "role": role,
                    "model": model,
                    "volume_bin": f"[{edges[i]:.1f},{edges[i + 1]:.1f})",
                    "n_instances": int(counts[i]),
                    "n_instances_cumulative": cumulative,
                    "pct_of_total_volume": (
                        float(bin_volume_sum[i] / total_volume * 100.0) if total_volume else 0.0
                    ),
                    "n_below_min_volume": n_below_min,
                    "n_above_max_volume": n_above_max,
                }
            )
    return pd.DataFrame(rows)


def build_connectivity_sweep_table(
    config: Config, samples: Optional[List[str]] = None
) -> pd.DataFrame:
    """GT-only connectivity sweep (6/18/26) -- segdx spec §4.7, §9 stage 2:
    "同一份資料用 6 / 18 / 26 各跑一次，只比 gt_count 與體積分佈". Backs
    ``figures/04_connectivity_sweep.png``.
    """
    samples = samples if samples is not None else discover_samples(config.dataset.base_dir)
    rows = []
    for sample in samples:
        vol, _ = load_volume(config.sample_mask_dir(sample))
        for connectivity in (6, 18, 26):
            labels = label_volume(vol, connectivity)
            comp = extract_components(
                labels,
                voxel_size=config.dataset.voxel_size,
                min_volume=config.size_class.min_volume,
                max_volume=config.size_class.max_volume,
            )
            volumes = comp["volume_voxel"].to_numpy(dtype=float)
            rows.append(
                {
                    "sample": sample,
                    "connectivity": connectivity,
                    "gt_count": int(len(comp)),
                    "median_volume_voxel": float(np.median(volumes)) if volumes.size else 0.0,
                    "n_below_min_volume": int((volumes <= config.size_class.min_volume).sum()),
                    "n_above_max_volume": int((volumes >= config.size_class.max_volume).sum()),
                }
            )
    return pd.DataFrame(rows)


def build_empty_slice_stats_table(
    config: Config, samples: Optional[List[str]] = None
) -> pd.DataFrame:
    """Per (sample, model): how many z-slices are empty (all-zero) in GT
    and in the prediction -- segdx spec §9 stage 2, needed to interpret
    the ``mcc_incl_empty_slices`` quirk (§3.3): empty slices get scored
    0.0 instead of excluded, which drags the averaged mcc down.
    """
    samples = samples if samples is not None else discover_samples(config.dataset.base_dir)
    rows = []
    for sample in samples:
        gt_vol, _ = load_volume(config.sample_mask_dir(sample))
        n_slices = gt_vol.shape[0]
        gt_empty = ~gt_vol.reshape(n_slices, -1).any(axis=1)
        for model in config.models:
            pred_vol, _ = load_volume(config.sample_pred_dir(sample, model))
            pred_empty = ~pred_vol.reshape(n_slices, -1).any(axis=1)
            both_empty = gt_empty & pred_empty
            rows.append(
                {
                    "sample": sample,
                    "model": model.name,
                    "n_slices_total": n_slices,
                    "n_slices_gt_empty": int(gt_empty.sum()),
                    "n_slices_pred_empty": int(pred_empty.sum()),
                    "n_slices_both_empty": int(both_empty.sum()),
                }
            )
    return pd.DataFrame(rows)
