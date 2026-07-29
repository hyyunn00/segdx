"""``segdx.toml`` schema, loader, and the five fail-fast validations from
segdx spec §6.

Deliberate deviation from the spec's literal example: TOML has no ``null``
literal (``tomllib`` rejects it as a parse error), so ``[parity].connectivity``
must be *omitted* to mean "pass None through to skimage's own default",
instead of writing ``connectivity = null`` as the spec's example text shows.
The semantics (fail through to skimage's full-connectivity default) are
unchanged; only the TOML spelling differs, because there's no valid TOML
spelling of the literal in the spec.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

from segdx.io import discover_samples

#: Connectivity values accepted by the diagnostic layer (cc3d/MARS
#: convention). segdx spec §4.7: "connectivity 不接受 None，強制顯式指定
#: 6 / 18 / 26".
VALID_CONNECTIVITY = (6, 18, 26)

#: The two archs the 2x2x2 factorial design expects (segdx spec §1.2).
EXPECTED_ARCHS_COUNT = 2


class ConfigError(Exception):
    """Raised for any fail-fast config-loading/validation failure."""


@dataclass(frozen=True)
class ModelConfig:
    name: str
    arch: str
    clahe: bool
    dark: bool

    @property
    def factor_key(self) -> Tuple[str, bool, bool]:
        return (self.arch, self.clahe, self.dark)


def input_dir_name(raw_name: str, dark: bool) -> str:
    """Derive the input-image folder name from ``dark`` (segdx spec §1.2,
    §6: "input_dir 由 dark 推導，不要手打"). ``dark=False`` reads the raw
    folder directly; ``dark=True`` reads the sibling ``{raw_name}_dark``
    folder.
    """
    return raw_name if not dark else f"{raw_name}_dark"


def pred_dir_name(raw_name: str, model_name: str) -> str:
    """Derive a model's prediction-folder name. Always prefixed with
    ``raw_name`` regardless of which input was actually used for inference
    (segdx spec §1.2) -- the folder name records nothing about clahe/dark;
    that knowledge lives only in the model-name suffix convention the
    config declares explicitly.
    """
    return f"{raw_name}_{model_name}_mask.scroll-tif"


@dataclass(frozen=True)
class DatasetConfig:
    base_dir: Path
    raw_name: str
    mask_name: str
    voxel_size: Tuple[float, float, float]  # (z, y, x), micrometers


@dataclass(frozen=True)
class TopologyConfig:
    connectivity: int
    tau: Tuple[float, ...]
    edge_metric: str


@dataclass(frozen=True)
class SizeClassConfig:
    min_volume: int
    max_volume: int


@dataclass(frozen=True)
class ParityConfig:
    min_iou: float
    min_size: int
    connectivity: Optional[int]  # passed to skimage as-is; None means skimage's own default
    hd_percentile: float


@dataclass(frozen=True)
class OutputConfig:
    results_dir: Path
    cache_dir: Path


@dataclass(frozen=True)
class Config:
    dataset: DatasetConfig
    topology: TopologyConfig
    size_class: SizeClassConfig
    parity: ParityConfig
    models: Tuple[ModelConfig, ...]
    output: OutputConfig
    config_path: Path
    raw_text: str

    def model_input_dir(self, model: ModelConfig) -> Path:
        return self.dataset.base_dir / input_dir_name(self.dataset.raw_name, model.dark)

    def model_pred_dir_name(self, model: ModelConfig) -> str:
        return pred_dir_name(self.dataset.raw_name, model.name)

    def sample_input_dir(self, sample: str, model: ModelConfig) -> Path:
        return self.dataset.base_dir / sample / input_dir_name(self.dataset.raw_name, model.dark)

    def sample_mask_dir(self, sample: str) -> Path:
        return self.dataset.base_dir / sample / self.dataset.mask_name

    def sample_pred_dir(self, sample: str, model: ModelConfig) -> Path:
        return self.dataset.base_dir / sample / self.model_pred_dir_name(model)


def _require(table: dict, key: str, section: str) -> Any:
    if key not in table:
        raise ConfigError(f"[{section}] 缺少必要欄位 '{key}'")
    return table[key]


def _parse_dataset(data: dict, config_dir: Path) -> DatasetConfig:
    table = data.get("dataset")
    if table is None:
        raise ConfigError("缺少 [dataset] 區段")
    base_dir_raw = _require(table, "base_dir", "dataset")
    base_dir = Path(base_dir_raw).expanduser()
    if not base_dir.is_absolute():
        base_dir = (config_dir / base_dir).resolve()
    raw_name = _require(table, "raw_name", "dataset")
    mask_name = _require(table, "mask_name", "dataset")
    voxel_size = _require(table, "voxel_size", "dataset")
    if not (isinstance(voxel_size, list) and len(voxel_size) == 3):
        raise ConfigError(f"[dataset].voxel_size 必須是 [z, y, x] 三個數字，收到 {voxel_size!r}")
    return DatasetConfig(
        base_dir=base_dir,
        raw_name=str(raw_name),
        mask_name=str(mask_name),
        voxel_size=(float(voxel_size[0]), float(voxel_size[1]), float(voxel_size[2])),
    )


def _parse_topology(data: dict) -> TopologyConfig:
    table = data.get("topology")
    if table is None:
        raise ConfigError("缺少 [topology] 區段")
    connectivity = _require(table, "connectivity", "topology")
    tau = _require(table, "tau", "topology")
    edge_metric = table.get("edge_metric", "gt_coverage")
    if not isinstance(tau, list) or not tau:
        raise ConfigError(f"[topology].tau 必須是非空數字陣列，收到 {tau!r}")
    return TopologyConfig(
        connectivity=int(connectivity),
        tau=tuple(float(t) for t in tau),
        edge_metric=str(edge_metric),
    )


def _parse_size_class(data: dict) -> SizeClassConfig:
    table = data.get("size_class")
    if table is None:
        raise ConfigError("缺少 [size_class] 區段")
    min_volume = _require(table, "min_volume", "size_class")
    max_volume = _require(table, "max_volume", "size_class")
    return SizeClassConfig(min_volume=int(min_volume), max_volume=int(max_volume))


def _parse_parity(data: dict) -> ParityConfig:
    table = data.get("parity")
    if table is None:
        raise ConfigError("缺少 [parity] 區段")
    min_iou = table.get("min_iou", 0.5)
    min_size = table.get("min_size", 0)
    hd_percentile = table.get("hd_percentile", 95.0)
    # See module docstring: TOML has no `null` literal, so an *absent* key
    # means None (skimage's own default), matching the spec's intent for
    # `connectivity = null`.
    connectivity = table.get("connectivity", None)
    return ParityConfig(
        min_iou=float(min_iou),
        min_size=int(min_size),
        connectivity=None if connectivity is None else int(connectivity),
        hd_percentile=float(hd_percentile),
    )


def _parse_models(data: dict) -> Tuple[ModelConfig, ...]:
    entries = data.get("models")
    if not entries:
        raise ConfigError("缺少 [[models]] 區段，或列表為空")
    models: List[ModelConfig] = []
    for i, entry in enumerate(entries):
        try:
            name = str(_require(entry, "name", f"models[{i}]"))
            arch = str(_require(entry, "arch", f"models[{i}]"))
            clahe = bool(_require(entry, "clahe", f"models[{i}]"))
            dark = bool(_require(entry, "dark", f"models[{i}]"))
        except ConfigError:
            raise
        models.append(ModelConfig(name=name, arch=arch, clahe=clahe, dark=dark))
    return tuple(models)


def _parse_output(data: dict, config_dir: Path) -> OutputConfig:
    table = data.get("output")
    if table is None:
        raise ConfigError("缺少 [output] 區段")
    results_dir = Path(_require(table, "results_dir", "output"))
    cache_dir = Path(_require(table, "cache_dir", "output"))
    if not results_dir.is_absolute():
        results_dir = config_dir / results_dir
    if not cache_dir.is_absolute():
        cache_dir = config_dir / cache_dir
    return OutputConfig(results_dir=results_dir, cache_dir=cache_dir)


def _validate(config: Config) -> None:
    """The five fail-fast validations from segdx spec §6."""
    errors: List[str] = []

    # 1. connectivity ∈ {6, 18, 26}
    if config.topology.connectivity not in VALID_CONNECTIVITY:
        errors.append(
            f"[topology].connectivity 必須是 {VALID_CONNECTIVITY} 其中之一，"
            f"收到 {config.topology.connectivity!r}"
        )

    # 2. 八個 model 條目存在，(arch, clahe, dark) 組合齊全且無重複
    factor_keys = [m.factor_key for m in config.models]
    if len(factor_keys) != len(set(factor_keys)):
        dupes = sorted({k for k in factor_keys if factor_keys.count(k) > 1})
        errors.append(f"[[models]] 的 (arch, clahe, dark) 組合有重複: {dupes}")

    archs = sorted({m.arch for m in config.models})
    if len(archs) != EXPECTED_ARCHS_COUNT:
        errors.append(f"預期恰好 {EXPECTED_ARCHS_COUNT} 種 arch，實際找到 {len(archs)} 種: {archs}")
    expected_combos = {
        (arch, clahe, dark) for arch in archs for clahe in (False, True) for dark in (False, True)
    }
    missing_combos = expected_combos - set(factor_keys)
    if missing_combos:
        errors.append(f"[[models]] 缺少下列 (arch, clahe, dark) 組合: {sorted(missing_combos)}")
    if len(config.models) != len(expected_combos):
        errors.append(
            f"預期 {len(expected_combos)} 個 model 條目（2x2x2 析因設計），"
            f"實際有 {len(config.models)} 個"
        )

    # Discover samples once, reused by validations 3 and 4.
    try:
        samples = discover_samples(config.dataset.base_dir)
    except FileNotFoundError as e:
        errors.append(str(e))
        samples = []
    if not samples:
        errors.append(f"在 base_dir={config.dataset.base_dir} 底下找不到任何 sample 資料夾")

    for sample in samples:
        for model in config.models:
            # 3. 每個 model 都能對應到實際存在的預測資料夾
            pred_dir = config.sample_pred_dir(sample, model)
            if not pred_dir.is_dir():
                errors.append(f"sample={sample} model={model.name}: 預測資料夾不存在: {pred_dir}")
            # 4. 每個 model 推導出的 input_dir 資料夾實際存在
            input_dir = config.sample_input_dir(sample, model)
            if not input_dir.is_dir():
                errors.append(f"sample={sample} model={model.name}: input_dir 不存在: {input_dir}")

    # 5. min_volume < max_volume
    if not (config.size_class.min_volume < config.size_class.max_volume):
        errors.append(
            f"[size_class].min_volume ({config.size_class.min_volume}) 必須小於 "
            f"max_volume ({config.size_class.max_volume})"
        )

    if errors:
        raise ConfigError("segdx.toml 驗證失敗:\n" + "\n".join(f"  - {e}" for e in errors))


def load_config(path: Path) -> Config:
    """Load and fully validate a ``segdx.toml`` file. Raises
    :class:`ConfigError` (fail-fast, all violations collected) on any
    problem -- never returns a partially-valid config.
    """
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config 檔案不存在: {path}")
    raw_text = path.read_text(encoding="utf-8")
    try:
        data = tomllib.loads(raw_text)
    except Exception as e:
        raise ConfigError(f"TOML 解析失敗: {e}") from e

    config_dir = path.parent

    config = Config(
        dataset=_parse_dataset(data, config_dir),
        topology=_parse_topology(data),
        size_class=_parse_size_class(data),
        parity=_parse_parity(data),
        models=_parse_models(data),
        output=_parse_output(data, config_dir),
        config_path=path,
        raw_text=raw_text,
    )
    _validate(config)
    return config
