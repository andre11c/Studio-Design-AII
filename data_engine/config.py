"""Load the Data Engine configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from data_engine.yaml_subset import loads


@dataclass(frozen=True)
class EngineConfig:
    """Runtime settings. Thresholds that affect leakage live here, not in code."""

    pipeline_version: str
    min_chars: int
    validation_ratio: float
    validation_modulus: int
    split_salt: str
    simhash_bits: int
    simhash_shingle_size: int
    simhash_hamming_threshold: int
    language_script_ratio_min: float
    creative_commons: tuple[str, ...]
    software_licenses: tuple[str, ...]
    software_material_kinds: tuple[str, ...]
    internal_license: str
    internal_holder: str

    @property
    def validation_threshold(self) -> int:
        """How many residues out of validation_modulus fall into validation."""
        return int(round(self.validation_ratio * self.validation_modulus))


def load_config(root: Path) -> EngineConfig:
    """Read configs/data_engine.yaml from the repository root."""
    path = root / "configs" / "data_engine.yaml"
    data = loads(path.read_text(encoding="utf-8"))
    return config_from_mapping(data)


def config_from_mapping(data: dict) -> EngineConfig:
    """Build a config object and reject missing or inconsistent values."""
    required = (
        "pipeline_version",
        "min_chars",
        "validation_ratio",
        "validation_modulus",
        "split_salt",
        "simhash_bits",
        "simhash_shingle_size",
        "simhash_hamming_threshold",
        "language_script_ratio_min",
        "creative_commons",
        "software_licenses",
        "software_material_kinds",
        "internal_license",
        "internal_holder",
    )
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError("config missing keys: " + ", ".join(missing))
    config = EngineConfig(
        pipeline_version=str(data["pipeline_version"]),
        min_chars=int(data["min_chars"]),
        validation_ratio=float(data["validation_ratio"]),
        validation_modulus=int(data["validation_modulus"]),
        split_salt=str(data["split_salt"]),
        simhash_bits=int(data["simhash_bits"]),
        simhash_shingle_size=int(data["simhash_shingle_size"]),
        simhash_hamming_threshold=int(data["simhash_hamming_threshold"]),
        language_script_ratio_min=float(data["language_script_ratio_min"]),
        creative_commons=tuple(str(item) for item in data["creative_commons"]),
        software_licenses=tuple(str(item) for item in data["software_licenses"]),
        software_material_kinds=tuple(str(item) for item in data["software_material_kinds"]),
        internal_license=str(data["internal_license"]),
        internal_holder=str(data["internal_holder"]),
    )
    _validate(config)
    return config


def _validate(config: EngineConfig) -> None:
    if config.min_chars < 1:
        raise ValueError("min_chars must be positive")
    if not 0 < config.validation_ratio < 1:
        raise ValueError("validation_ratio must be between 0 and 1")
    if config.validation_modulus < 1:
        raise ValueError("validation_modulus must be positive")
    if not config.split_salt:
        raise ValueError("split_salt must be non-empty")
    if not 1 <= config.simhash_bits <= 64:
        raise ValueError("simhash_bits must be from 1 to 64")
    if config.simhash_shingle_size < 1:
        raise ValueError("simhash_shingle_size must be positive")
    if config.simhash_hamming_threshold < 0:
        raise ValueError("simhash_hamming_threshold must be zero or positive")
    if config.simhash_hamming_threshold >= config.simhash_bits:
        raise ValueError("simhash_hamming_threshold must be below the bit width")
    if not 0 < config.language_script_ratio_min <= 1:
        raise ValueError("language_script_ratio_min must be in (0, 1]")
    if not config.creative_commons or not config.software_licenses:
        raise ValueError("license lists must not be empty")
    if not config.internal_license or not config.internal_holder:
        raise ValueError("internal license identity must be set")
